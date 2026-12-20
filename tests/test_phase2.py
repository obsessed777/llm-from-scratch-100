from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

MODULES_DIR = Path(__file__).resolve().parent.parent / "modules"
if str(MODULES_DIR) not in sys.path:
    sys.path.insert(0, str(MODULES_DIR))

m_moe = importlib.import_module("06_moe")
m_mla = importlib.import_module("07_mla")
m_lora = importlib.import_module("08_lora_qlora")
m_bpe = importlib.import_module("09_bpe_tokenizer")


class TestPhase2Modules(unittest.TestCase):
    def test_sparse_moe_output_aux_loss_and_grads(self) -> None:
        torch.manual_seed(0)
        moe = m_moe.SparseMoE(d_model=64, d_ff=128, n_experts=4, top_k=2, use_shared_expert=True)
        x = torch.randn(2, 12, 64, requires_grad=True)
        y, aux_loss = moe(x)
        self.assertEqual(y.shape, x.shape)
        self.assertGreater(aux_loss.item(), 0.0)

        (y.sum() + 0.01 * aux_loss).backward()
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())
        self.assertIsNotNone(moe.router.weight.grad)

    def test_mla_cache_equivalence_causality_and_compression(self) -> None:
        torch.manual_seed(0)
        mla = m_mla.MultiHeadLatentAttention(
            d_model=128, n_heads=4, d_nope=24, d_rope=8, d_kv_latent=32, max_seq_len=64
        ).eval()
        x = torch.randn(1, 20, 128)

        with torch.no_grad():
            full = mla(x)
            cache = m_mla.MLACache(1, max_seq_len=20, d_kv_latent=32, d_rope=8)
            prefill = mla(x[:, :8], cache=cache)
            steps = [mla(x[:, t : t + 1], cache=cache) for t in range(8, 20)]
            cached = torch.cat([prefill, *steps], dim=1)

            # Causality check: modifying last token must not change earlier outputs
            x_mod = x.clone()
            x_mod[:, -1, :] += 5.0
            full_mod = mla(x_mod)

        self.assertTrue(torch.allclose(full, cached, atol=1e-5))
        self.assertTrue(torch.allclose(full[:, :-1, :], full_mod[:, :-1, :], atol=1e-6))

        # Verify compressed KV-cache is strictly smaller than MHA
        mha_elems = 2 * mla.n_heads * (mla.d_nope + mla.d_rope)
        mla_elems = mla.d_kv_latent + mla.d_rope
        self.assertGreater(mha_elems / mla_elems, 4.0)

    def test_lora_zero_init_merge_unmerge_and_4bit_quant(self) -> None:
        torch.manual_seed(0)
        base = nn.Linear(64, 64, bias=False)
        x = torch.randn(2, 6, 64)
        base_out = base(x).detach()

        lora = m_lora.LoRALinear(base, rank=4, alpha=8.0)
        # Zero-init B -> output before training must equal base exactly
        self.assertTrue(torch.allclose(lora(x), base_out, atol=1e-6))
        self.assertFalse(lora.base.weight.requires_grad)

        # After updating B, merged and unmerged must match
        with torch.no_grad():
            lora.lora_b.normal_(0, 0.05)
        y_unmerged = lora(x)
        self.assertFalse(torch.allclose(y_unmerged, base_out, atol=1e-4))
        lora.merge_weights()
        y_merged = lora(x)
        self.assertTrue(torch.allclose(y_unmerged, y_merged, atol=1e-5))
        lora.unmerge_weights()
        self.assertTrue(torch.allclose(lora(x), y_unmerged, atol=1e-5))

        # 4-bit blockwise quantization accuracy check
        q, scales, orig_shape = m_lora.quantize_4bit_blockwise(base.weight, block_size=32)
        recon = m_lora.dequantize_4bit_blockwise(q, scales, orig_shape)
        self.assertEqual(recon.shape, base.weight.shape)
        rel_err = ((base.weight - recon).norm() / base.weight.norm()).item()
        self.assertLess(rel_err, 0.15)

    def test_bpe_tokenizer_roundtrip_and_compression(self) -> None:
        corpus = "attention is all you need! локальные LLM и KV-кэш 🚀 " * 6
        tok = m_bpe.BPETokenizer()
        tok.train(corpus, vocab_size=290)

        for sample in [
            "attention is all you need!",
            "локальные LLM и KV-кэш 🚀",
            "unseen_symbols_12345_тест",
        ]:
            ids = tok.encode(sample)
            self.assertEqual(tok.decode(ids), sample)

        compressed = tok.encode("attention is all you need! локальные LLM")
        raw_len = len("attention is all you need! локальные LLM".encode("utf-8"))
        self.assertLess(len(compressed), raw_len)


if __name__ == "__main__":
    unittest.main()
