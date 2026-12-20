<div align="center">

# `llm-from-scratch-100`

**Modern LLM building blocks — RMSNorm, SwiGLU, RoPE, GQA, KV-Cache, Sparse MoE, DeepSeek MLA, LoRA + 4-bit Quant, BPE, and a trainable Mini-LLM — each in ~100 lines of pure PyTorch.**

[![CI](https://github.com/obsessed777/llm-from-scratch-100/actions/workflows/ci.yml/badge.svg)](https://github.com/obsessed777/llm-from-scratch-100/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obsessed777/llm-from-scratch-100/blob/main/notebooks/playground.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)

[Modules](#the-10-modules) • [Why This Repo](#why-this-repo) • [Architecture](#architecture-map) • [Math Cheat Sheet](#math--intuition-cheat-sheet) • [Benchmarks](#benchmarks) • [Quick Start](#quick-start) • [Study Guide](#how-to-study-with-this-repo)

</div>

---

## Why This Repo?

Most LLM codebases fall into one of two extremes:
- **Production frameworks** (`transformers`, `vLLM`, `Megatron`) bury a 30-line idea inside 3,000 lines of config classes, kernel dispatch, and backwards-compatibility shims.
- **Classic tutorials** stop at 2019 GPT-2 (`LayerNorm` + learned positional embeddings + vanilla MHA + GELU) and skip the components that actually power **Llama 3, Qwen 3, Gemma 3, Mistral, and DeepSeek-V3**.

**`llm-from-scratch-100`** bridges that gap:
- **Strict ~100-line budget** — every module in `modules/` is self-contained, zero-framework pure PyTorch, and enforced under 120 SLOC by CI ([`scripts/check_line_budget.py`](scripts/check_line_budget.py)).
- **Mathematically verified** — not toy pseudocode: every module is tested against PyTorch reference ops (`nn.RMSNorm`, `F.scaled_dot_product_attention`), causality checks, bit-exact cache equivalence, and gradient flow.
- **Runnable in 5 seconds** — every file has a built-in `__main__` demo, runs on CPU or GPU, and can be launched in 1 click on Google Colab.

---

## The 10 Modules

| # | Module | Modern Models Using It | SLOC | What's Implemented & Verified |
| :-: | :--- | :--- | :-: | :--- |
| **01** | [`01_rmsnorm.py`](modules/01_rmsnorm.py) | Llama 3, Qwen 3, Gemma 3, DeepSeek | `13` | FP32-safe RMSNorm without mean/bias; matches `torch.nn.RMSNorm` (`< 1e-6`) |
| **02** | [`02_swiglu.py`](modules/02_swiglu.py) | Llama 3, Qwen 3, Mistral, DeepSeek | `16` | 3-matrix gated FFN (`SiLU(x W_g) * x W_u`), `8/3 * d_model` rounding |
| **03** | [`03_rope.py`](modules/03_rope.py) | Llama 3, Qwen 3, Gemma 3, Mistral | `31` | Precomputed `cos/sin` rotation of `Q, K`; proves `(m - n)` invariance |
| **04** | [`04_gqa_attention.py`](modules/04_gqa_attention.py) | Llama 3 (8/32), Qwen 3 (8/32) | `44` | Unified MHA / MQA / GQA with causal mask; matches PyTorch `SDPA` |
| **05** | [`05_kv_cache.py`](modules/05_kv_cache.py) | Every autoregressive LLM engine | `58` | Pre-allocated static `KVCache` (prefill + decode); matches full forward (`< 1e-5`) |
| **06** | [`06_moe.py`](modules/06_moe.py) | Mixtral, Qwen 3 MoE, DeepSeek-V3 | `51` | Top-K router + Switch load-balancing `aux_loss` + always-on Shared Expert |
| **07** | [`07_mla.py`](modules/07_mla.py) | DeepSeek-V2, DeepSeek-V3, R1 | `73` | Compressed KV latent `c_kv` + decoupled RoPE key `k_r` + `MLACache` |
| **08** | [`08_lora_qlora.py`](modules/08_lora_qlora.py) | PEFT / Unsloth / Axolotl | `48` | Frozen base + `LoRALinear` (`merge`/`unmerge`) + blockwise 4-bit quantization |
| **09** | [`09_bpe_tokenizer.py`](modules/09_bpe_tokenizer.py) | GPT-2/4, Llama 3, Qwen, DeepSeek | `48` | Byte-level UTF-8 BPE (`train`, `encode`, `decode`) — zero `<unk>` tokens |
| **10** | [`10_mini_llm.py`](modules/10_mini_llm.py) | Full Llama 3 / Qwen 3 stack | `102` | Complete trainable LLM (RMSNorm + RoPE + GQA + SwiGLU + tied head + KV-Cache) |

---

## Architecture Map

How the standalone modules snap together into a modern decoder-only Transformer:

```mermaid
flowchart TD
    BPE["09_bpe_tokenizer.py\nUTF-8 Byte-Level BPE"] --> EMB["Token Embedding\n(Weight-Tied with LM Head)"]
    EMB --> NORM1["01_rmsnorm.py\nPre-RMSNorm"]
    NORM1 --> ROPE["03_rope.py\nRotary Pos Embeddings"]
    ROPE --> ATTN["04_gqa_attention.py + 05_kv_cache.py\nGrouped-Query Attention + KV-Cache"]
    MLA["07_mla.py\nDeepSeek MLA\n(compressed KV latent)"] -. "drop-in replacement" .-> ATTN
    ATTN --> RES1["+ Residual"]
    RES1 --> NORM2["01_rmsnorm.py\nPre-RMSNorm"]
    NORM2 --> FFN["02_swiglu.py\nSwiGLU Gated FFN"]
    MOE["06_moe.py\nSparse MoE + Aux Loss\n+ Shared Expert"] -. "drop-in replacement" .-> FFN
    FFN --> RES2["+ Residual (× N layers)"]
    RES2 --> OUT["Final RMSNorm → LM Head\n(10_mini_llm.py)"]
    LORA["08_lora_qlora.py\nLoRA + 4-bit Quant"] -. "fine-tuning adapters" .-> ATTN
    LORA -. "fine-tuning adapters" .-> FFN
```

---

## Math & Intuition Cheat Sheet

<details>
<summary><b>Click to expand formulas for RMSNorm, SwiGLU, RoPE, GQA, MoE, MLA, and LoRA</b></summary>

1. **RMSNorm (`01_rmsnorm.py`)** — drops mean-centering and bias from LayerNorm:
   $$\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}, \qquad y = \frac{x}{\text{RMS}(x)} \odot \gamma$$

2. **SwiGLU (`02_swiglu.py`)** — gated FFN with hidden width $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$:
   $$\text{SwiGLU}(x) = \bigl(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\bigr) W_{\text{down}}$$

3. **RoPE (`03_rope.py`)** — rotates each 2D pair $(x_{2i}, x_{2i+1})$ at position $m$ by angle $m\theta_i$, where $\theta_i = \text{base}^{-2i/d}$:
   $$\langle \text{RoPE}(q, m), \text{RoPE}(k, n) \rangle = f(q, k, m - n)$$

4. **GQA KV-Cache (`04_gqa_attention.py`, `05_kv_cache.py`)** — $n_{\text{kv}} \ll n_{\text{heads}}$ shrinks cache memory by $n_{\text{heads}} / n_{\text{kv}}$:
   $$\text{KV}_{\text{bytes}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot S \cdot B \cdot b_{\text{elem}}$$

5. **Sparse MoE Load-Balancing Loss (`06_moe.py`)** — prevents all tokens collapsing onto one expert (ideal value $= 1.0$):
   $$\mathcal{L}_{\text{aux}} = E \sum_{i=1}^{E} f_i \cdot P_i$$
   where $f_i$ is the fraction of tokens routed to expert $i$ and $P_i$ is the mean router probability for expert $i$.

6. **DeepSeek MLA (`07_mla.py`)** — projects hidden state $x$ into a single latent vector $c_{\text{KV}} = \text{RMSNorm}(x W_{DKV})$ of size $d_c \ll 2 n_h d_h$ and caches only $(c_{\text{KV}}, k_{\text{rope}})$.

7. **LoRA (`08_lora_qlora.py`)** — freezes $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, trains low-rank $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$ ($B$ zero-initialized):
   $$W_{\text{merged}} = W + \frac{\alpha}{r} B A$$

</details>

---

## Benchmarks

### 1. KV-Cache Autoregressive Decode Speedup
Measured by [`benchmarks/bench_kv_cache.py`](benchmarks/bench_kv_cache.py) on `MiniLLM` (4 layers, `d=128`, GQA `2/4`, CPU):

![KV-Cache Speedup](assets/kv_cache_speedup.svg)

| Generated Tokens | No Cache | With KV-Cache | Speedup |
| :-: | :-: | :-: | :-: |
| 64 | 240.1 ms | 174.6 ms | **1.37×** |
| 128 | 538.9 ms | 390.3 ms | **1.38×** |
| 256 | 1186.3 ms | 545.8 ms | **2.17×** |
| 384 | 2797.8 ms | 1002.2 ms | **2.79×** |

### 2. KV-Cache Memory: MHA vs GQA vs DeepSeek MLA vs MQA
Measured by [`benchmarks/bench_memory_gqa_mla.py`](benchmarks/bench_memory_gqa_mla.py) for an 8B-class 32-layer model (`d_head = 128`, BF16, `batch = 1`):

![KV-Cache Memory Comparison](assets/kv_memory_comparison.svg)

| Attention Type | 8k ctx | 32k ctx | 128k ctx | vs MHA |
| :--- | :-: | :-: | :-: | :-: |
| **MHA** (32/32 heads) | 4.00 GB | 16.00 GB | 64.00 GB | `1.0×` |
| **GQA** (8/32, Llama 3 / Qwen 3) | 1.00 GB | 4.00 GB | 16.00 GB | **`4.0×` smaller** |
| **MLA** (DeepSeek latent `512+64`) | 0.28 GB | 1.12 GB | 4.50 GB | **`14.2×` smaller** |
| **MQA** (1/32 head) | 0.12 GB | 0.50 GB | 2.00 GB | **`32.0×` smaller** |

> **Companion Tool:** Want to calculate exact VRAM, decode `tok/s`, and QLoRA training hours for any real Hugging Face model on your GPU? Check out **[vramfit](https://github.com/obsessed777/vramfit)** (`pip install vramfit-cli`).

---

## Quick Start

### Option 1: Run in Browser (No Install)
Click [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obsessed777/llm-from-scratch-100/blob/main/notebooks/playground.ipynb) to run all 10 modules, tests, benchmarks, and `MiniLLM` training directly in Google Colab.

### Option 2: Run Locally
```bash
git clone https://github.com/obsessed777/llm-from-scratch-100.git
cd llm-from-scratch-100

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Run any module directly:
```bash
python modules/03_rope.py
python modules/06_moe.py
python modules/07_mla.py
python modules/10_mini_llm.py
```

Example output of `python modules/10_mini_llm.py` (~3 seconds on CPU):
```text
MiniLLM initialized: 329,376 params
step   1 | loss = 90.3209
step  50 | loss = 0.2773
step 100 | loss = 0.0002
Generated: vramfit calculates LLM memory. mini-llm learns attention
```

Run all 10 numerical/gradient tests and the ~100-line SLOC budget check:
```bash
python -m unittest discover -s tests -v
python scripts/check_line_budget.py
```

---

## Repository Layout

```text
llm-from-scratch-100/
├── modules/                 # 10 standalone ~100-line PyTorch implementations
│   ├── 01_rmsnorm.py        #   RMSNorm (13 SLOC)
│   ├── 02_swiglu.py         #   SwiGLU Gated FFN (16 SLOC)
│   ├── 03_rope.py           #   Rotary Positional Embeddings (31 SLOC)
│   ├── 04_gqa_attention.py  #   MHA / MQA / GQA (44 SLOC)
│   ├── 05_kv_cache.py       #   Prefill + Decode KV-Cache (58 SLOC)
│   ├── 06_moe.py            #   Sparse MoE + Aux Loss + Shared Expert (51 SLOC)
│   ├── 07_mla.py            #   DeepSeek Multi-Head Latent Attention (73 SLOC)
│   ├── 08_lora_qlora.py     #   LoRA + Merge + 4-bit Blockwise Quant (48 SLOC)
│   ├── 09_bpe_tokenizer.py  #   UTF-8 Byte-Level BPE Tokenizer (48 SLOC)
│   └── 10_mini_llm.py       #   Assembled Trainable Mini-LLM (102 SLOC)
├── tests/                   # Numerical equivalence, causality & gradient tests
├── benchmarks/              # KV-Cache speedup & MHA/GQA/MLA memory benchmarks
├── notebooks/               # 1-click Google Colab playground
├── scripts/                 # SLOC line-budget checker enforced in CI
├── assets/                  # Generated dark-theme SVG benchmark charts
└── ROADMAP.md               # Phased development checklist
```

---

## How to Study With This Repo

1. **Read in order (`01` → `10`)** — each file takes ~5–10 minutes and introduces one modern LLM idea in isolation.
2. **Active recall drill (best way to prep for AI Research Engineering):**
   - Pick a module (e.g., `03_rope.py` or `07_mla.py`), delete the body of `forward()`, and rewrite it from scratch.
   - Run `python -m unittest discover -s tests -v` — the tests will immediately verify whether your math, shapes, causality, and gradients match the reference.
3. **Experiment:** swap `SwiGLU` in `10_mini_llm.py` for `SparseMoE` (`06_moe.py`), or wrap the linear layers with `LoRALinear` (`08_lora_qlora.py`) and compare trainable parameter counts!

---

## Contributing & License

Pull requests for additional modern ~100-line modules (e.g., **FlashAttention tiling**, **Speculative Decoding**, **GRPO / DPO loss**, **Muon optimizer**) are welcome — just keep each module ≤ 120 SLOC and include an equivalence test in `tests/`.

Released under the [MIT License](LICENSE).
