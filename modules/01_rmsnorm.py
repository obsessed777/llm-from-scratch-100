"""01_rmsnorm.py — Root Mean Square Layer Normalization (RMSNorm).

Used in Llama, Qwen, Gemma, Mistral, and DeepSeek instead of LayerNorm.
Why: drops mean-centering and bias, saving ~10-15% normalization compute
while keeping training stability identical.

Formula:
    RMS(x) = sqrt(mean(x^2, dim=-1) + eps)
    y = (x / RMS(x)) * weight
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute variance in float32 for numerical stability under bf16/fp16
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 * rms).to(dtype=x.dtype)
        return normed * self.weight


if __name__ == "__main__":
    torch.manual_seed(0)
    d_model = 512
    x = torch.randn(2, 16, d_model)

    ours = RMSNorm(d_model)
    ref = nn.RMSNorm(d_model, eps=1e-6)
    with torch.no_grad():
        ref.weight.copy_(ours.weight)

    y_ours = ours(x)
    y_ref = ref(x)
    max_diff = (y_ours - y_ref).abs().max().item()
    print(f"Input:  {tuple(x.shape)} -> Output: {tuple(y_ours.shape)}")
    print(f"Max diff vs torch.nn.RMSNorm: {max_diff:.2e}")
    assert torch.allclose(y_ours, y_ref, atol=1e-6)
