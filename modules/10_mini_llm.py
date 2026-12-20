"""10_mini_llm.py — Modern Mini-LLM assembled from our ~100-line modules.

Architecture (Llama 3 / Qwen 3 style):
    Token Embedding -> N x [Pre-RMSNorm -> GQA + RoPE + KV-Cache -> Residual
                            Pre-RMSNorm -> SwiGLU FFN           -> Residual]
                    -> Final RMSNorm -> Tied LM Head
"""

from __future__ import annotations

import importlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

RMSNorm = importlib.import_module("01_rmsnorm").RMSNorm
SwiGLU = importlib.import_module("02_swiglu").SwiGLU
rope_mod = importlib.import_module("03_rope")
repeat_kv = importlib.import_module("04_gqa_attention").repeat_kv
KVCache = importlib.import_module("05_kv_cache").KVCache


@dataclass
class MiniLLMConfig:
    vocab_size: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    max_seq_len: int = 256
    rope_base: float = 10_000.0


class TransformerBlock(nn.Module):
    def __init__(self, cfg: MiniLLMConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads

        self.norm1 = RMSNorm(cfg.d_model)
        self.w_q = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model)

    def _attention(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: KVCache | None
    ) -> torch.Tensor:
        bsz, q_len, _ = x.shape
        past_len = cache.pos if cache is not None else 0

        q = self.w_q(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = rope_mod.apply_rope(q, cos, sin, start_pos=past_len)
        k = rope_mod.apply_rope(k, cos, sin, start_pos=past_len)
        if cache is not None:
            k, v = cache.update(k, v)

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if q_len > 1:
            q_idx = torch.arange(past_len, past_len + q_len, device=x.device).unsqueeze(1)
            k_idx = torch.arange(k.size(2), device=x.device).unsqueeze(0)
            scores = scores.masked_fill(k_idx > q_idx, float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.w_o(out)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        x = x + self._attention(self.norm1(x), cos, sin, cache)
        return x + self.ffn(self.norm2(x))


class MiniLLM(nn.Module):
    def __init__(self, cfg: MiniLLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        cos, sin = rope_mod.precompute_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx: torch.Tensor, caches: list[KVCache] | None = None) -> torch.Tensor:
        x = self.tok_emb(idx)
        for i, layer in enumerate(self.layers):
            cache = caches[i] if caches is not None else None
            x = layer(x, self.rope_cos, self.rope_sin, cache)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int, use_cache: bool = True) -> torch.Tensor:
        out = prompt.clone()
        caches = None
        if use_cache:
            head_dim = self.cfg.d_model // self.cfg.n_heads
            caches = [
                KVCache(out.size(0), self.cfg.n_kv_heads, self.cfg.max_seq_len, head_dim, out.device, self.tok_emb.weight.dtype)
                for _ in range(self.cfg.n_layers)
            ]
            logits = self(out, caches=caches)
        else:
            logits = self(out)

        for _ in range(max_new_tokens):
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            out = torch.cat([out, next_tok], dim=1)
            logits = self(next_tok, caches=caches) if use_cache else self(out)
        return out


if __name__ == "__main__":
    torch.manual_seed(42)
    text = "vramfit calculates LLM memory. mini-llm learns attention, rope, gqa, swiglu, and kv-cache! " * 8
    data = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)

    cfg = MiniLLMConfig(vocab_size=256, d_model=96, n_layers=3, n_heads=4, n_kv_heads=2, max_seq_len=128)
    model = MiniLLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    params = sum(p.numel() for p in model.parameters())
    print(f"MiniLLM initialized: {params:,} params")

    x, y = data[:96].unsqueeze(0), data[1:97].unsqueeze(0)
    for step in range(1, 101):
        loss = F.cross_entropy(model(x).view(-1, cfg.vocab_size), y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (1, 50, 100):
            print(f"step {step:3d} | loss = {loss.item():.4f}")

    model.eval()
    prompt = torch.tensor([list(b"vramfit ")], dtype=torch.long)
    gen = model.generate(prompt, max_new_tokens=48, use_cache=True)[0]
    print("Generated:", bytes(gen.tolist()).decode("utf-8", errors="replace"))
