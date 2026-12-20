"""07_mla.py — Multi-Head Latent Attention (MLA, DeepSeek-V2 / V3 style).

Why: standard MHA caches both K and V (2 * n_heads * head_dim per token).
MLA compresses the hidden state into ONE low-rank latent vector `c_kv` of size
`d_kv_latent << 2 * n_heads * head_dim` and caches ONLY `c_kv` plus a tiny
decoupled rotary key `k_rope` — shrinking KV-cache by 4x-8x while keeping
full multi-head expressivity!
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x_even * cos - x_odd * sin, x_even * sin + x_odd * cos), dim=-1)
    return out.flatten(-2)


class MLACache:
    """Stores ONLY compressed KV latent `c_kv` and decoupled `k_rope`."""

    def __init__(self, bsz: int, max_seq_len: int, d_kv_latent: int, d_rope: int, device=None, dtype=torch.float32) -> None:
        self.c_kv = torch.zeros(bsz, max_seq_len, d_kv_latent, device=device, dtype=dtype)
        self.k_rope = torch.zeros(bsz, 1, max_seq_len, d_rope, device=device, dtype=dtype)
        self.pos = 0

    def update(self, new_c_kv: torch.Tensor, new_k_rope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = new_c_kv.size(1)
        end = self.pos + t
        self.c_kv[:, self.pos : end, :] = new_c_kv
        self.k_rope[:, :, self.pos : end, :] = new_k_rope
        self.pos = end
        return self.c_kv[:, :end, :], self.k_rope[:, :, :end, :]


class MultiHeadLatentAttention(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_nope: int = 24,
        d_rope: int = 8,
        d_kv_latent: int = 48,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_nope = d_nope
        self.d_rope = d_rope
        self.d_kv_latent = d_kv_latent
        self.d_qk = d_nope + d_rope

        # Query projections (content + decoupled RoPE)
        self.w_q_nope = nn.Linear(d_model, n_heads * d_nope, bias=False)
        self.w_q_rope = nn.Linear(d_model, n_heads * d_rope, bias=False)

        # KV compression -> latent c_kv, then up-projections to K_nope and V
        self.w_dkv = nn.Linear(d_model, d_kv_latent, bias=False)
        self.kv_norm = nn.RMSNorm(d_kv_latent)
        self.w_uk = nn.Linear(d_kv_latent, n_heads * d_nope, bias=False)
        self.w_uv = nn.Linear(d_kv_latent, n_heads * d_nope, bias=False)
        self.w_kr = nn.Linear(d_model, d_rope, bias=False)  # shared RoPE key across heads
        self.w_o = nn.Linear(n_heads * d_nope, d_model, bias=False)

        inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, d_rope, 2).float() / d_rope))
        angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)

    def forward(self, x: torch.Tensor, cache: MLACache | None = None) -> torch.Tensor:
        bsz, q_len, _ = x.shape
        past_len = cache.pos if cache is not None else 0
        cos = self.cos[past_len : past_len + q_len].view(1, 1, q_len, -1)
        sin = self.sin[past_len : past_len + q_len].view(1, 1, q_len, -1)

        q_nope = self.w_q_nope(x).view(bsz, q_len, self.n_heads, self.d_nope).transpose(1, 2)
        q_rope = _rotate_half(self.w_q_rope(x).view(bsz, q_len, self.n_heads, self.d_rope).transpose(1, 2), cos, sin)
        q = torch.cat([q_nope, q_rope], dim=-1)

        c_kv = self.kv_norm(self.w_dkv(x))
        k_rope = _rotate_half(self.w_kr(x).view(bsz, q_len, 1, self.d_rope).transpose(1, 2), cos, sin)
        if cache is not None:
            c_kv, k_rope = cache.update(c_kv, k_rope)

        k_len = c_kv.size(1)
        k_nope = self.w_uk(c_kv).view(bsz, k_len, self.n_heads, self.d_nope).transpose(1, 2)
        v = self.w_uv(c_kv).view(bsz, k_len, self.n_heads, self.d_nope).transpose(1, 2)
        k = torch.cat([k_nope, k_rope.expand(-1, self.n_heads, -1, -1)], dim=-1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_qk)
        if q_len > 1:
            q_idx = torch.arange(past_len, past_len + q_len, device=x.device).unsqueeze(1)
            k_idx = torch.arange(k_len, device=x.device).unsqueeze(0)
            scores = scores.masked_fill(k_idx > q_idx, float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.w_o(out)


if __name__ == "__main__":
    torch.manual_seed(0)
    mla = MultiHeadLatentAttention(d_model=256, n_heads=8, d_nope=24, d_rope=8, d_kv_latent=48).eval()
    x = torch.randn(1, 32, 256)
    with torch.no_grad():
        full = mla(x)
        cache = MLACache(1, max_seq_len=32, d_kv_latent=48, d_rope=8)
        prefill = mla(x[:, :16], cache=cache)
        dec = [mla(x[:, t : t + 1], cache=cache) for t in range(16, 32)]
        cached = torch.cat([prefill, *dec], dim=1)
    mha_elems = 2 * mla.n_heads * (mla.d_nope + mla.d_rope)
    mla_elems = mla.d_kv_latent + mla.d_rope
    print(f"Max diff (full vs MLACache): {(full - cached).abs().max().item():.2e}")
    print(f"KV-cache elems/token: MHA={mha_elems} vs MLA={mla_elems} ({mha_elems / mla_elems:.1f}x smaller)")
