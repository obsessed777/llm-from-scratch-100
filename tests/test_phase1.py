from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MODULES_DIR = Path(__file__).resolve().parent.parent / "modules"
if str(MODULES_DIR) not in sys.path:
    sys.path.insert(0, str(MODULES_DIR))

m_rms = importlib.import_module("01_rmsnorm")
m_swi = importlib.import_module("02_swiglu")
m_rope = importlib.import_module("03_rope")
m_gqa = importlib.import_module("04_gqa_attention")
m_kv = importlib.import_module("05_kv_cache")
m_llm = importlib.import_module("10_mini_llm")


class TestPhase1Modules(unittest.TestCase):
    def test_rmsnorm_matches_pytorch(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(2, 12, 64, requires_grad=True)
        ours = m_rms.RMSNorm(64, eps=1e-6)
        ref = nn.RMSNorm(64, eps=1e-6)
        with torch.no_grad():
            ref.weight.copy_(ours.weight)

        y_ours = ours(x)
        y_ref = ref(x)
        self.assertTrue(torch.allclose(y_ours, y_ref, atol=1e-6))
        y_ours.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())

    def test_swiglu_shapes_and_param_count(self) -> None:
        torch.manual_seed(0)
        d_model = 128
        ffn = m_swi.SwiGLU(d_model)
        x = torch.randn(2, 8, d_model, requires_grad=True)
        y = ffn(x)
        self.assertEqual(y.shape, x.shape)
        expected_params = 3 * d_model * ffn.d_ff
        actual_params = sum(p.numel() for p in ffn.parameters())
        self.assertEqual(actual_params, expected_params)
        y.sum().backward()
        self.assertFalse(torch.isnan(x.grad).any())

    def test_rope_relative_position_invariance(self) -> None:
        torch.manual_seed(0)
        cos, sin = m_rope.precompute_rope_cache(64, head_dim=32)
        q = torch.randn(1, 2, 1, 32)
        k = torch.randn(1, 2, 1, 32)

        d1 = (m_rope.apply_rope(q, cos, sin, 3) * m_rope.apply_rope(k, cos, sin, 10)).sum()
        d2 = (m_rope.apply_rope(q, cos, sin, 23) * m_rope.apply_rope(k, cos, sin, 30)).sum()
        self.assertTrue(torch.allclose(d1, d2, atol=1e-5))

    def test_gqa_matches_sdpa_and_is_causal(self) -> None:
        torch.manual_seed(0)
        gqa = m_gqa.GroupedQueryAttention(d_model=64, n_heads=4, n_kv_heads=2).eval()
        x = torch.randn(2, 10, 64)
        y = gqa(x, is_causal=True)

        # Verify against PyTorch scaled_dot_product_attention
        bsz, seq_len, _ = x.shape
        q = gqa.w_q(x).view(bsz, seq_len, 4, 16).transpose(1, 2)
        k = m_gqa.repeat_kv(gqa.w_k(x).view(bsz, seq_len, 2, 16).transpose(1, 2), 2)
        v = m_gqa.repeat_kv(gqa.w_v(x).view(bsz, seq_len, 2, 16).transpose(1, 2), 2)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ref = gqa.w_o(ref.transpose(1, 2).contiguous().view(bsz, seq_len, 64))
        self.assertTrue(torch.allclose(y, ref, atol=1e-5))

        # Verify causality: changing last token must not alter earlier outputs
        x_mod = x.clone()
        x_mod[:, -1, :] += 10.0
        y_mod = gqa(x_mod, is_causal=True)
        self.assertTrue(torch.allclose(y[:, :-1, :], y_mod[:, :-1, :], atol=1e-6))

    def test_kv_cache_matches_full_forward(self) -> None:
        torch.manual_seed(0)
        attn = m_kv.CachedCausalAttention(d_model=64, n_heads=4, n_kv_heads=2).eval()
        x = torch.randn(1, 24, 64)

        with torch.no_grad():
            full_out = attn(x)
            cache = m_kv.KVCache(1, 2, max_seq_len=24, head_dim=16)
            out_prefill = attn(x[:, :10], cache=cache)
            out_decode = [attn(x[:, t : t + 1], cache=cache) for t in range(10, 24)]
            cached_out = torch.cat([out_prefill, *out_decode], dim=1)

        self.assertTrue(torch.allclose(full_out, cached_out, atol=1e-5))

    def test_mini_llm_overfit_and_cached_generation_equivalence(self) -> None:
        torch.manual_seed(0)
        cfg = m_llm.MiniLLMConfig(vocab_size=64, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=32)
        model = m_llm.MiniLLM(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)

        seq = torch.randint(0, 64, (1, 17))
        x, y = seq[:, :-1], seq[:, 1:]
        loss_start = F.cross_entropy(model(x).view(-1, 64), y.view(-1)).item()
        for _ in range(40):
            loss = F.cross_entropy(model(x).view(-1, 64), y.view(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        loss_end = loss.item()
        self.assertLess(loss_end, loss_start * 0.25)

        model.eval()
        prompt = seq[:, :6]
        gen_cached = model.generate(prompt, max_new_tokens=8, use_cache=True)
        gen_uncached = model.generate(prompt, max_new_tokens=8, use_cache=False)
        self.assertTrue(torch.equal(gen_cached, gen_uncached))


if __name__ == "__main__":
    unittest.main()
