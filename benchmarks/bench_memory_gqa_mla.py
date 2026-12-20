"""Compare KV-Cache memory (GB) for an 8B-class 32-layer model:
MHA (32/32) vs GQA (8/32, Llama 3 / Qwen 3) vs MQA (1/32) vs DeepSeek MLA.

Prints a comparison table and writes a dark-theme SVG chart to
assets/kv_memory_comparison.svg.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def kv_cache_gb(
    n_layers: int,
    ctx_len: int,
    elems_per_token_per_layer: int,
    bytes_per_elem: int = 2,  # bf16 / fp16
) -> float:
    total_bytes = n_layers * ctx_len * elems_per_token_per_layer * bytes_per_elem
    return total_bytes / (1024**3)


def render_svg(items: list[tuple[str, float, str]], ctx_len: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 760, 270
    left, top, max_bar_w = 240, 62, 410
    max_gb = max(x[1] for x in items)

    rows_svg = []
    for i, (label, gb, color) in enumerate(items):
        y = top + i * 46
        bw = max(6.0, (gb / max_gb) * max_bar_w)
        saving = max_gb / gb
        tag = "baseline" if i == 0 else f"{saving:.1f}x smaller"
        rows_svg.append(
            f'<text x="{left - 14}" y="{y + 20}" fill="#e6edf3" font-size="13" text-anchor="end">{label}</text>'
            f'<rect x="{left}" y="{y + 4}" width="{bw:.1f}" height="24" rx="5" fill="{color}"/>'
            f'<text x="{left + bw + 10:.1f}" y="{y + 21}" fill="#c9d1d9" font-size="12">{gb:.2f} GB ({tag})</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="{w}" height="{h}" rx="12" fill="#0d1117" stroke="#30363d"/>
  <text x="24" y="34" fill="#e6edf3" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="700">KV-Cache VRAM at {ctx_len:,} Context (32 layers, d_head=128, BF16, batch=1)</text>
  <g font-family="Consolas, Menlo, monospace">
    {''.join(rows_svg)}
  </g>
</svg>
"""
    out_path.write_text(svg, encoding="utf-8")


def main() -> None:
    n_layers = 32
    d_head = 128
    # Elements cached per token per layer:
    # MHA (32 KV heads): 2 * 32 * 128 = 8192
    # GQA (8 KV heads, Llama 3 / Qwen 3): 2 * 8 * 128 = 2048
    # MLA (DeepSeek-V2/V3 style: d_kv_latent=512 + d_rope=64): 576
    # MQA (1 KV head): 2 * 1 * 128 = 256
    configs = [
        ("MHA (32/32 heads)", 2 * 32 * d_head, "#f85149"),
        ("GQA (8/32, Llama/Qwen)", 2 * 8 * d_head, "#d29922"),
        ("MLA (DeepSeek latent)", 512 + 64, "#58a6ff"),
        ("MQA (1/32 head)", 2 * 1 * d_head, "#3fb950"),
    ]

    print(f"{'Attention Type':<24} | {'8k ctx':>9} | {'32k ctx':>9} | {'128k ctx':>9}")
    print("-" * 62)
    chart_items: list[tuple[str, float, str]] = []
    for name, elems, color in configs:
        g8 = kv_cache_gb(n_layers, 8192, elems)
        g32 = kv_cache_gb(n_layers, 32768, elems)
        g128 = kv_cache_gb(n_layers, 131072, elems)
        print(f"{name:<24} | {g8:>6.2f} GB | {g32:>6.2f} GB | {g128:>6.2f} GB")
        chart_items.append((name, g32, color))

    out = ROOT / "assets" / "kv_memory_comparison.svg"
    render_svg(chart_items, ctx_len=32768, out_path=out)
    print(f"\nSaved chart -> {out}")


if __name__ == "__main__":
    main()
