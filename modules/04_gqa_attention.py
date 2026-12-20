"""04_gqa_attention.py — Multi-Head (MHA), Multi-Query (MQA), and Grouped-Query Attention (GQA).

Used in Llama 3 (GQA 8/32), Qwen 3 (GQA 8/32), Gemma 3, and Mistral.
Why: sharing K and V heads across groups of Q heads shrinks the KV-cache by
(n_heads / n_kv_heads)x (typically 4x-8x) with almost zero quality loss.
  - n_kv_heads == n_heads  -> standard MHA
  - n_kv_heads == 1        -> MQA
  - 1 < n_kv_heads < n_heads -> GQA
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand (B, n_kv_heads, T, head_dim) -> (B, n_kv_heads * n_rep, T, head_dim)."""
    if n_rep == 1:
        return x
    bsz, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x.unsqueeze(2)
        .expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)
    )


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_heads
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // self.n_kv_heads

        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        # Manual scaled dot-product attention: softmax(Q K^T / sqrt(d)) V
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if is_causal:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        out = torch.matmul(probs, v)  # (B, n_heads, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.w_o(out)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 16, 256)
    gqa = GroupedQueryAttention(d_model=256, n_heads=8, n_kv_heads=2)
    y = gqa(x)
    kv_saving = gqa.n_heads / gqa.n_kv_heads
    print(f"GQA ({gqa.n_kv_heads}/{gqa.n_heads} heads) -> Output: {tuple(y.shape)} | KV-cache reduction: {kv_saving:.0f}x")
