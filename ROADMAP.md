# Roadmap и TODO — `llm-from-scratch-100`

**Цель:** коллекция чистых, самодостаточных реализаций ключевых компонентов современных LLM (Llama 3 / Qwen 3 / DeepSeek-V3) на чистом PyTorch — каждый модуль в **~100 строках кода**, с тестами численной эквивалентности, бенчмарками и сборкой в рабочий Mini-LLM.

---

## Фаза 0 — Инфраструктура
- [x] Создать структуру проекта `llm-from-scratch-100/`, `pyproject.toml`, `.gitignore`.
- [x] Поднять виртуальное окружение `.venv` и установить `torch` (`torch-2.16.0+cpu`).
- [x] Написать `scripts/check_line_budget.py` — автопроверка лимита SLOC (≤ 120 строк кода без комментариев/docstrings) на каждый модуль.
- [x] Настроить GitHub Actions CI (`.github/workflows/ci.yml`: тесты + проверка бюджета строк).

---

## Фаза 1 — Ядро современного трансформера (v0.1 MVP)
- [x] **`modules/01_rmsnorm.py`** (13 SLOC) — RMSNorm: нормализация без вычитания среднего и без bias, проверка против `torch.nn.RMSNorm`.
- [x] **`modules/02_swiglu.py`** (16 SLOC) — SwiGLU FFN: 3 матрицы (`gate`, `up`, `down`) вместо 2, скрытая размерность `8/3 * d_model`.
- [x] **`modules/03_rope.py`** (31 SLOC) — Rotary Positional Embeddings (RoPE): поворот пар координат в `Q` и `K`, инвариантность к относительному сдвигу `(m - n)`.
- [x] **`modules/04_gqa_attention.py`** (44 SLOC) — MHA / MQA / GQA: единый класс внимания с каузальной маской, проверка против `F.scaled_dot_product_attention`.
- [x] **`modules/05_kv_cache.py`** (58 SLOC) — KV-Cache: prefill + потокенный decode с точной эквивалентностью полному пересчёту.
- [x] **`modules/10_mini_llm.py`** (102 SLOC) — Сборка Modern Mini-LLM (RMSNorm + RoPE + GQA + SwiGLU + KV-Cache) + быстрый скрипт обучения и генерации текста.
- [x] **`tests/test_phase1.py`** (6/6 тестов OK) — Численные тесты эквивалентности, каузальности, градиентов и overfit-тест `MiniLLM`.

---

## Фаза 2 — Продвинутые архитектуры и дообучение (v0.2 Research Stack)
- [x] **`modules/06_moe.py`** (51 SLOC) — Sparse Mixture of Experts: Top-K роутер, load-balancing auxiliary loss, shared expert (в стиле DeepSeek/Mixtral).
- [x] **`modules/07_mla.py`** (73 SLOC) — Multi-Head Latent Attention (DeepSeek-V2/V3): сжатие KV в низкоразмерный латентный вектор (`d_c << n_heads * d_head`).
- [x] **`modules/08_lora_qlora.py`** (48 SLOC) — LoRA (`W + (alpha/r) * B @ A`, слияние весов `merge_weights()`) + наглядная блочная 4-битная квантизация.
- [x] **`modules/09_bpe_tokenizer.py`** (48 SLOC) — Минимальный Byte-Pair Encoding токенизатор с нуля (`train`, `encode`, `decode`, поддержка UTF-8).
- [x] **`tests/test_phase2.py`** (10/10 тестов OK) — Тесты для MoE, MLA, LoRA и BPE.

---

## Фаза 3 — Бенчмарки, визуализация и релиз (v0.3 Star Polish)
- [x] **`benchmarks/bench_kv_cache.py`** — Замер ускорения KV-Cache (`64 → 384` токенов, до `2.8×`) + векторный график `assets/kv_cache_speedup.svg`.
- [x] **`benchmarks/bench_memory_gqa_mla.py`** — Сравнение расхода памяти KV-кэша (MHA vs GQA vs MLA vs MQA: до `14.2×` экономии с MLA) + `assets/kv_memory_comparison.svg` и кросс-ссылка на `vramfit`.
- [x] **`notebooks/playground.ipynb`** — Общий интерактивный ноутбук с кнопкой **«Open in Colab»** в `README.md`.
- [x] **`README.md`** — Финальное оформление с таблицей всех 10 модулей, реальным SLOC, Mermaid-архитектурой, графиками и примерами запуска.
- [x] **Релиз на GitHub** (`obsessed777/llm-from-scratch-100`).
