"""Benchmark autoregressive generation speed: No Cache vs KV-Cache.

Runs our MiniLLM (10_mini_llm.py) across multiple generation lengths,
prints a summary table, and writes a dark-theme SVG chart to assets/kv_cache_speedup.svg.
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "modules"))
m_llm = importlib.import_module("10_mini_llm")


def measure_ms(fn, repeats: int = 2) -> float:
    fn()  # warmup
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return min(times)


def render_svg(rows: list[tuple[int, float, float, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 760, 320
    left, top, chart_w, chart_h = 85, 58, 635, 195
    max_ms = max(r[1] for r in rows) * 1.15

    bars = []
    group_w = chart_w / len(rows)
    bar_w = min(46, group_w * 0.30)

    # Grid lines
    grid = []
    for i in range(5):
        val = max_ms * i / 4
        y = top + chart_h - (chart_h * i / 4)
        grid.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        grid.append(f'<text x="{left - 10}" y="{y + 4:.1f}" fill="#8b949e" font-size="11" text-anchor="end">{val:.0f} ms</text>')

    for idx, (n_tok, no_cache, with_cache, speedup) in enumerate(rows):
        cx = left + group_w * (idx + 0.5)
        h1 = (no_cache / max_ms) * chart_h
        h2 = (with_cache / max_ms) * chart_h
        x1 = cx - bar_w - 4
        x2 = cx + 4
        y1 = top + chart_h - h1
        y2 = top + chart_h - h2

        bars.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bar_w:.1f}" height="{h1:.1f}" rx="4" fill="#f85149"/>')
        bars.append(f'<text x="{x1 + bar_w / 2:.1f}" y="{y1 - 6:.1f}" fill="#ffa198" font-size="11" text-anchor="middle">{no_cache:.0f}ms</text>')

        bars.append(f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bar_w:.1f}" height="{h2:.1f}" rx="4" fill="#3fb950"/>')
        bars.append(f'<text x="{x2 + bar_w / 2:.1f}" y="{y2 - 6:.1f}" fill="#7ee787" font-size="11" text-anchor="middle">{with_cache:.0f}ms</text>')

        bars.append(f'<text x="{cx:.1f}" y="{top + chart_h + 20}" fill="#e6edf3" font-size="12" font-weight="600" text-anchor="middle">{n_tok} tok</text>')
        bars.append(f'<text x="{cx:.1f}" y="{top + chart_h + 36}" fill="#58a6ff" font-size="11" text-anchor="middle">{speedup:.1f}x faster</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="{w}" height="{h}" rx="12" fill="#0d1117" stroke="#30363d"/>
  <text x="24" y="32" fill="#e6edf3" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="700">KV-Cache Decode Latency (MiniLLM: 4 layers, d=128, GQA 2/4)</text>
  <rect x="520" y="18" width="12" height="12" rx="2" fill="#f85149"/>
  <text x="537" y="28" fill="#c9d1d9" font-family="Segoe UI, Arial, sans-serif" font-size="12">No Cache</text>
  <rect x="620" y="18" width="12" height="12" rx="2" fill="#3fb950"/>
  <text x="637" y="28" fill="#c9d1d9" font-family="Segoe UI, Arial, sans-serif" font-size="12">KV-Cache</text>
  <g font-family="Consolas, Menlo, monospace">
    {''.join(grid)}
    {''.join(bars)}
  </g>
</svg>
"""
    out_path.write_text(svg, encoding="utf-8")


def main() -> None:
    torch.manual_seed(0)
    cfg = m_llm.MiniLLMConfig(vocab_size=256, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, max_seq_len=600)
    model = m_llm.MiniLLM(cfg).eval()
    prompt = torch.randint(0, 256, (1, 16))

    lengths = [64, 128, 256, 384]
    rows: list[tuple[int, float, float, float]] = []
    print(f"{'Tokens':>8} | {'No Cache (ms)':>14} | {'KV-Cache (ms)':>14} | {'Speedup':>8}")
    print("-" * 54)
    for n_tok in lengths:
        t_no = measure_ms(lambda n=n_tok: model.generate(prompt, n, use_cache=False), repeats=2)
        t_kv = measure_ms(lambda n=n_tok: model.generate(prompt, n, use_cache=True), repeats=2)
        speedup = t_no / max(t_kv, 1e-6)
        rows.append((n_tok, t_no, t_kv, speedup))
        print(f"{n_tok:>8} | {t_no:>14.1f} | {t_kv:>14.1f} | {speedup:>7.2f}x")

    out = ROOT / "assets" / "kv_cache_speedup.svg"
    render_svg(rows, out)
    print(f"\nSaved chart -> {out}")


if __name__ == "__main__":
    main()
