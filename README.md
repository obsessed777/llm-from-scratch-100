# llm-from-scratch-100

Clean, standalone **~100-line PyTorch implementations** of the core building blocks inside modern LLMs (Llama 3, Qwen 3, Gemma 3, Mistral, DeepSeek-V3) — zero external frameworks, every module verified by numerical equivalence & gradient tests.

> Every file in `modules/` is self-contained and runnable directly (`python modules/03_rope.py`) so you can read the math, inspect tensor shapes, and verify correctness in under 10 minutes.

## Modules

| # | File | Topic | SLOC | Status |
| :-: | :--- | :--- | :-: | :-: |
| 01 | [`modules/01_rmsnorm.py`](modules/01_rmsnorm.py) | RMSNorm (vs `torch.nn.RMSNorm`) | 13 | Done |
| 02 | [`modules/02_swiglu.py`](modules/02_swiglu.py) | SwiGLU Gated FFN (`8/3 * d_model`) | 16 | Done |
| 03 | [`modules/03_rope.py`](modules/03_rope.py) | Rotary Positional Embeddings (RoPE) | 31 | Done |
| 04 | [`modules/04_gqa_attention.py`](modules/04_gqa_attention.py) | MHA / MQA / Grouped-Query Attention | 44 | Done |
| 05 | [`modules/05_kv_cache.py`](modules/05_kv_cache.py) | Incremental KV-Cache (Prefill + Decode) | 58 | Done |
| 06 | `modules/06_moe.py` | Sparse Mixture of Experts (Top-K + Aux Loss) | — | Planned (v0.2) |
| 07 | `modules/07_mla.py` | DeepSeek Multi-Head Latent Attention (MLA) | — | Planned (v0.2) |
| 08 | `modules/08_lora_qlora.py` | LoRA Adapter + Weight Merge + 4-bit Quant | — | Planned (v0.2) |
| 09 | `modules/09_bpe_tokenizer.py` | Byte-Pair Encoding (BPE) Tokenizer | — | Planned (v0.2) |
| 10 | [`modules/10_mini_llm.py`](modules/10_mini_llm.py) | Full Trainable Modern Mini-LLM + KV-Cache Gen | 102 | Done |

## Quick Start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Run any module directly to see its built-in demo and math check:

```bash
python modules/01_rmsnorm.py
python modules/03_rope.py
python modules/05_kv_cache.py
python modules/10_mini_llm.py
```

Run all equivalence & gradient tests + the ~100-line budget check:

```bash
python -m unittest discover -s tests -v
python scripts/check_line_budget.py
```

## Roadmap
See [`ROADMAP.md`](ROADMAP.md) for the full phased development checklist.

## License
MIT
