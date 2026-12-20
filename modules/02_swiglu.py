"""02_swiglu.py — SwiGLU Gated Feed-Forward Network.

Used in Llama 3, Qwen 3, Mistral, and DeepSeek instead of 2-layer ReLU/GELU MLP.
Why: gating (SiLU(x W_gate) * (x W_up)) lets the network selectively filter
features per dimension, improving perplexity at the same parameter budget.

Because SwiGLU uses 3 linear projections instead of 2, modern LLMs shrink the
hidden dimension from 4 * d_model to ~ (8/3) * d_model (rounded to a multiple
of 64 or 256 for Tensor Core efficiency) to keep total params constant.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def swiglu_hidden_dim(d_model: int, multiple_of: int = 64) -> int:
    """Standard Llama/Qwen hidden size: ~8/3 * d_model rounded to multiple_of."""
    raw = int(2 * (4 * d_model) / 3)
    return multiple_of * ((raw + multiple_of - 1) // multiple_of)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, bias: bool = False) -> None:
        super().__init__()
        self.d_ff = d_ff if d_ff is not None else swiglu_hidden_dim(d_model)
        self.w_gate = nn.Linear(d_model, self.d_ff, bias=bias)
        self.w_up = nn.Linear(d_model, self.d_ff, bias=bias)
        self.w_down = nn.Linear(self.d_ff, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SiLU(x) = x * sigmoid(x), also known as Swish
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    d_model = 512
    ffn = SwiGLU(d_model)
    x = torch.randn(2, 16, d_model)
    y = ffn(x)
    params = sum(p.numel() for p in ffn.parameters())
    classic_params = 2 * d_model * (4 * d_model)
    print(f"d_model={d_model}, d_ff={ffn.d_ff} -> Output: {tuple(y.shape)}")
    print(f"SwiGLU params: {params:,} vs classic 4x MLP: {classic_params:,}")
