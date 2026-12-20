"""08_lora_qlora.py — LoRA Low-Rank Adapter + Weight Merge + Blockwise 4-bit Quantization.

Why: full fine-tuning updates all W parameters and stores huge AdamW states.
LoRA freezes W and learns a low-rank update:
    y = x W^T + (alpha / r) * x A^T B^T,   where A is (r, in), B is (out, r)
Initializing B = 0 guarantees identical output before training; after training,
merging (alpha / r) * B @ A directly into W gives ZERO inference overhead.

Also includes symmetric blockwise 4-bit quantization (the core memory-saving
idea behind QLoRA's frozen 4-bit base weights).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = rank
        self.scale = alpha / rank
        self.merged = False

        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=base.weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:
            return out
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b)
        return out + self.scale * delta

    @torch.no_grad()
    def merge_weights(self) -> None:
        if not self.merged:
            self.base.weight.add_(self.scale * (self.lora_b @ self.lora_a))
            self.merged = True

    @torch.no_grad()
    def unmerge_weights(self) -> None:
        if self.merged:
            self.base.weight.sub_(self.scale * (self.lora_b @ self.lora_a))
            self.merged = False


def quantize_4bit_blockwise(weight: torch.Tensor, block_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Symmetric signed int4 [-7, 7] per-block quantization (QLoRA concept)."""
    orig_shape = tuple(weight.shape)
    flat = weight.detach().float().reshape(-1)
    pad = (-flat.numel()) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    scales = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.round(blocks / scales).clamp(-7, 7).to(torch.int8)
    return q, scales.squeeze(-1), orig_shape


def dequantize_4bit_blockwise(q: torch.Tensor, scales: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    blocks = q.float() * scales.unsqueeze(-1)
    numel = math.prod(orig_shape)
    return blocks.reshape(-1)[:numel].view(orig_shape)


if __name__ == "__main__":
    torch.manual_seed(0)
    base = nn.Linear(256, 256, bias=False)
    lora = LoRALinear(base, rank=8, alpha=16.0)
    x = torch.randn(2, 10, 256)

    # Simulate trained adapter weights and verify merge == unmerged
    with torch.no_grad():
        lora.lora_b.normal_(0, 0.02)
    y_unmerged = lora(x)
    lora.merge_weights()
    y_merged = lora(x)

    trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    total = sum(p.numel() for p in lora.parameters())
    q, scales, shape = quantize_4bit_blockwise(base.weight, block_size=64)
    recon = dequantize_4bit_blockwise(q, scales, shape)
    rel_err = (base.weight - recon).norm() / base.weight.norm()
    print(f"LoRA trainable: {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)")
    print(f"Merge max diff: {(y_unmerged - y_merged).abs().max().item():.2e} | 4-bit rel error: {rel_err:.4f}")
