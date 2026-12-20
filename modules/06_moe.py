"""06_moe.py — Sparse Mixture of Experts (Mixtral / DeepSeek-V3 style).

Why: instead of activating all FFN weights for every token, a learned router
picks only the top-K experts per token. Total parameters (and knowledge capacity)
scale up 8x-16x while FLOPs per token stay small.

Includes:
  - Top-K softmax router with weight renormalization
  - Switch-Transformer load-balancing auxiliary loss (prevents expert collapse)
  - Optional always-on Shared Expert (DeepSeek-V2/V3 design)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SparseMoE(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int = 8,
        top_k: int = 2,
        use_shared_expert: bool = True,
    ) -> None:
        super().__init__()
        if not (1 <= top_k <= n_experts):
            raise ValueError("top_k must be between 1 and n_experts")
        self.n_experts = n_experts
        self.top_k = top_k

        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(d_model, d_ff) for _ in range(n_experts)])
        self.shared_expert = SwiGLUExpert(d_model, d_ff) if use_shared_expert else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        flat_x = x.reshape(-1, d_model)  # (N, d_model)
        n_tokens = flat_x.size(0)

        # Route each token to top-K experts
        router_probs = F.softmax(self.router(flat_x).float(), dim=-1)  # (N, E)
        topk_probs, topk_idx = torch.topk(router_probs, self.top_k, dim=-1)
        topk_weights = (topk_probs / topk_probs.sum(dim=-1, keepdim=True)).to(dtype=x.dtype)

        # Load-balancing auxiliary loss: E * sum_i (f_i * P_i), ideal = 1.0
        one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).float()  # (N, K, E)
        tokens_frac = one_hot.mean(dim=(0, 1))  # fraction of assignments per expert
        mean_prob = router_probs.mean(dim=0)
        aux_loss = self.n_experts * torch.sum(tokens_frac * mean_prob)

        # Dispatch tokens to their selected experts
        out = torch.zeros_like(flat_x)
        for expert_id, expert in enumerate(self.experts):
            token_pos, slot = torch.where(topk_idx == expert_id)
            if token_pos.numel() == 0:
                continue
            expert_out = expert(flat_x[token_pos])
            weights = topk_weights[token_pos, slot].unsqueeze(-1)
            out.index_add_(0, token_pos, expert_out * weights)

        if self.shared_expert is not None:
            out = out + self.shared_expert(flat_x)

        return out.view(bsz, seq_len, d_model), aux_loss


if __name__ == "__main__":
    torch.manual_seed(0)
    moe = SparseMoE(d_model=128, d_ff=256, n_experts=8, top_k=2, use_shared_expert=True)
    x = torch.randn(2, 16, 128)
    y, aux_loss = moe(x)
    total_params = sum(p.numel() for p in moe.parameters())
    active_experts = moe.top_k + (1 if moe.shared_expert else 0)
    print(f"SparseMoE (8 experts, top-{moe.top_k} + shared) -> Output: {tuple(y.shape)}")
    print(f"Total params: {total_params:,} | Active experts/token: {active_experts}/9 | aux_loss: {aux_loss.item():.4f}")
