"""03_rope.py — Rotary Positional Embeddings (RoPE).

Used in Llama, Qwen, Gemma, Mistral, and DeepSeek.
Why: instead of adding position vectors to token embeddings, RoPE rotates pairs
of dimensions in Q and K by angle (pos * theta_i). Because rotation is orthogonal,
the dot product <RoPE(q, m), RoPE(k, n)> depends ONLY on relative distance (m - n).
"""

from __future__ import annotations

import torch


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    base: float = 10_000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute (cos, sin) tables of shape (max_seq_len, head_dim // 2)."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

    # Frequencies: theta_i = base^(-2i / head_dim)
    dim_indices = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (dim_indices / head_dim))

    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int = 0,
) -> torch.Tensor:
    """Apply rotary embedding to Q or K of shape (B, n_heads, T, head_dim)."""
    seq_len = x.size(2)
    cos_slice = cos[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
    sin_slice = sin[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)

    # Split last dim into pairs (x_even, x_odd) and rotate each 2D vector
    x_fp32 = x.float()
    x_even = x_fp32[..., 0::2]
    x_odd = x_fp32[..., 1::2]

    rot_even = x_even * cos_slice - x_odd * sin_slice
    rot_odd = x_even * sin_slice + x_odd * cos_slice

    out = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
    return out.to(dtype=x.dtype)


if __name__ == "__main__":
    torch.manual_seed(0)
    cos, sin = precompute_rope_cache(max_seq_len=128, head_dim=64)

    # Verify relative-position property: dot(RoPE(q, m), RoPE(k, n)) == dot(RoPE(q, m+d), RoPE(k, n+d))
    q = torch.randn(1, 1, 1, 64)
    k = torch.randn(1, 1, 1, 64)

    dot_1 = (apply_rope(q, cos, sin, start_pos=5) * apply_rope(k, cos, sin, start_pos=12)).sum()
    dot_2 = (apply_rope(q, cos, sin, start_pos=25) * apply_rope(k, cos, sin, start_pos=32)).sum()
    diff = (dot_1 - dot_2).abs().item()
    print(f"dot(pos 5, 12) = {dot_1.item():.6f} | dot(pos 25, 32) = {dot_2.item():.6f} | diff = {diff:.2e}")
    assert torch.allclose(dot_1, dot_2, atol=1e-5)
