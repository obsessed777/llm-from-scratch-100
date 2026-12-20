"""05_kv_cache.py — Incremental KV-Cache Decoding (Prefill vs Decode).

Why: without a KV-cache, generating N tokens recomputes K and V for all previous
tokens at every step -> O(N^2) attention work per generation. With a pre-allocated
KV-cache, each new token computes Q/K/V only for itself and attends to cached K/V
-> O(N) per step, giving 5x-20x faster autoregressive decoding.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class KVCache:
    """Pre-allocated static KV buffer for a single attention layer."""

    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        shape = (batch_size, n_kv_heads, max_seq_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.pos = 0

    def update(self, new_k: torch.Tensor, new_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = new_k.size(2)
        end = self.pos + seq_len
        self.k[:, :, self.pos : end, :] = new_k
        self.v[:, :, self.pos : end, :] = new_v
        self.pos = end
        return self.k[:, :, :end, :], self.v[:, :, :end, :]


class CachedCausalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // self.n_kv_heads

        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        bsz, q_len, _ = x.shape
        q = self.w_q(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_len = cache.pos if cache is not None else 0
        if cache is not None:
            k, v = cache.update(k, v)

        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(-1, -1, self.n_rep, -1, -1).reshape(bsz, self.n_heads, -1, self.head_dim)
            v = v.unsqueeze(2).expand(-1, -1, self.n_rep, -1, -1).reshape(bsz, self.n_heads, -1, self.head_dim)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if q_len > 1:
            k_len = k.size(2)
            q_idx = torch.arange(past_len, past_len + q_len, device=x.device).unsqueeze(1)
            k_idx = torch.arange(k_len, device=x.device).unsqueeze(0)
            scores = scores.masked_fill(k_idx > q_idx, float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.w_o(out)


if __name__ == "__main__":
    torch.manual_seed(0)
    attn = CachedCausalAttention(d_model=256, n_heads=8, n_kv_heads=2).eval()
    x = torch.randn(1, 128, 256)

    with torch.no_grad():
        t0 = time.perf_counter()
        full_out = attn(x)
        t_full = (time.perf_counter() - t0) * 1000

        cache = KVCache(1, 2, max_seq_len=128, head_dim=32)
        t0 = time.perf_counter()
        prefill = attn(x[:, :64], cache=cache)
        steps = [prefill] + [attn(x[:, i : i + 1], cache=cache) for i in range(64, 128)]
        cached_out = torch.cat(steps, dim=1)
        t_cached = (time.perf_counter() - t0) * 1000

    max_diff = (full_out - cached_out).abs().max().item()
    print(f"Max diff (full vs prefill+64 decode steps): {max_diff:.2e}")
    print(f"Full forward: {t_full:.2f} ms | Prefill+Decode: {t_cached:.2f} ms")
    assert torch.allclose(full_out, cached_out, atol=1e-5)
