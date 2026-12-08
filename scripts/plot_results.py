"""Draw the results figure for the README from a run's summary.json. Standard library only.

    python scripts/plot_results.py runs/test150 --out docs/img/test150.svg

Left panel: answer nugget recall, each condition minus the R0 baseline, paired over the same
questions, with the 95% bootstrap interval, for both judges. Right panel: mean tokens per question.
Rows line up across the panels. The SVG follows the viewer's light/dark setting and every mark has a
<title> tooltip with the exact numbers; the README table carries the same values.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

LABELS = {
    "A2": ("A2", "Agent · 3 个检索工具"),
    "A1": ("A1", "Agent · 只用混合检索"),
    "A2-tight": ("A2-tight", "A2 · 上下文预算 8k"),
    "R0-wide": ("R0-wide", "单次 RAG · 读 12k token"),
    "R0": ("R0", "单次 RAG（基线）"),
    "A2-ctx": ("A2-ctx", "A2 · 不做上下文管理"),
    "D0": ("D0", "DocsGPT 原生 RAG（复现）"),
}
ORDER = ["A2", "A1", "A2-tight", "A2-ctx", "R0-wide", "R0", "D0"]

STYLE = """
  .surface { fill: #ffffff; }
  .ink { fill: #191919; }
  .ink2 { fill: #666666; }
  .grid { stroke: #e7e7e7; stroke-width: 1; }
  .axis { stroke: #c2c2c2; stroke-width: 1; }
  .s1 { fill: #257de0; } .s1l { stroke: #257de0; }
  .s2 { fill: #f47230; } .s2l { stroke: #f47230; }
  .bar { fill: #6a4ce2; }
  .ring { stroke: #ffffff; stroke-width: 2; }
  text { font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; }
  .num { font-variant-numeric: tabular-nums; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #191919; }
    .ink { fill: #efefef; }
    .ink2 { fill: #9c9c9c; }
    .grid { stroke: #303030; }
    .axis { stroke: #474747; }
    .s1 { fill: #338ced; } .s1l { stroke: #338ced; }
    .s2 { fill: #e76624; } .s2l { stroke: #e76624; }
    .bar { fill: #9887ef; }
    .ring { stroke: #191919; }
  }
"""


def _nice_step(span: float, target: int = 5) -> float:
    raw = span / target
    power = 10 ** math.floor(math.log10(raw))
    for mult in (1, 2, 2.5, 5, 10):
        if raw <= mult * power:
            return mult * power
    return 10 * power


def _ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    step = _nice_step(hi - lo, target)
    start = math.floor(lo / step) * step
    ticks, value = [], start
    while not ticks or ticks[-1] < hi - step * 1e-6:   # the last tick covers the largest value
        ticks.append(round(value, 10))
        value += step
    return ticks


def _compact(value: float) -> str:
    return f"{value / 1000:g}K" if value >= 1000 else f"{value:g}"


def _signed(value: float) -> str:
    return f"{value:+.3f}".replace("-", "−")


def render(summary: dict, title: str, subtitle: str, baseline: str = "R0") -> str:
    conditions = summary["conditions"]
    rows = [c for c in ORDER if c in conditions] + [c for c in conditions if c not in ORDER]
    has2 = "nugget_recall2" in summary.get("metrics", [])
    deltas = {}
    for c in rows:
        if c == baseline:
            continue
        pair = summary["paired"].get(f"{c} - {baseline}", {})
        deltas[c] = {"judge": pair.get("nugget_recall"), "judge2": pair.get("nugget_recall2") if has2 else None}

    width, row_h, top = 960, 46, 122
    height = top + row_h * len(rows) + 56
    label_w, a_x0, a_x1, b_x0, b_x1 = 200, 214, 596, 690, 900
    values = [v for d in deltas.values() for k in ("judge", "judge2") if d[k] for v in (d[k]["ci_low"], d[k]["ci_high"])]
    lo, hi = min(values + [-0.02]), max(values + [0.05])
    pad = (hi - lo) * 0.06
    a_ticks = _ticks(lo - pad, hi + pad)
    a_lo, a_hi = a_ticks[0], a_ticks[-1]

    def ax(v: float) -> float:
        return a_x0 + (v - a_lo) / (a_hi - a_lo) * (a_x1 - a_x0)

    tokens = {c: conditions[c]["means"].get("total_tokens", 0) for c in rows}
    b_ticks = _ticks(0, max(tokens.values()) * 1.05, 4)
    b_hi = b_ticks[-1]

    def bx(v: float) -> float:
        return b_x0 + v / b_hi * (b_x1 - b_x0)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'role="img" aria-labelledby="t d">',
           f'<title id="t">{escape(title)}</title><desc id="d">{escape(subtitle)}</desc>',
           f"<style>{STYLE}</style>",
           f'<rect class="surface" x="0" y="0" width="{width}" height="{height}" rx="8"/>',
           f'<text class="ink" x="24" y="34" font-size="18" font-weight="600">{escape(title)}</text>',
           f'<text class="ink2" x="24" y="56" font-size="13">{escape(subtitle)}</text>']

    # panel headings and legend
    out.append(f'<text class="ink" x="{a_x0}" y="86" font-size="13" font-weight="600">答案要点覆盖率：相对 {baseline} 的配对差值</text>')
    out.append(f'<text class="ink" x="{b_x0}" y="86" font-size="13" font-weight="600">每题 token（输入 + 输出）</text>')
    legend_y = 104
    lx = a_x0
    out.append(f'<circle class="s1" cx="{lx}" cy="{legend_y - 4}" r="4.5"/>'
               f'<text class="ink2" x="{lx + 9}" y="{legend_y}" font-size="12">主评审</text>')
    if has2:
        out.append(f'<path class="s2" d="M{lx + 70} {legend_y - 10} l5.5 5.5 l-5.5 5.5 l-5.5 -5.5z"/>'
                   f'<text class="ink2" x="{lx + 80}" y="{legend_y}" font-size="12">第二评审（另一模型）</text>')

    plot_top, plot_bottom = top - 6, top + row_h * len(rows) - 6
    for t in a_ticks:
        x = ax(t)
        cls = "axis" if abs(t) < 1e-9 else "grid"
        out.append(f'<line class="{cls}" x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" y2="{plot_bottom}"/>')
        out.append(f'<text class="ink2 num" x="{x:.1f}" y="{plot_bottom + 18}" font-size="11" text-anchor="middle">'
                   f'{"0" if abs(t) < 1e-9 else _signed(t).rstrip("0").rstrip(".")}</text>')
    for t in b_ticks:
        x = bx(t)
        out.append(f'<line class="{"axis" if t == 0 else "grid"}" x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" '
                   f'y2="{plot_bottom}"/>')
        out.append(f'<text class="ink2 num" x="{x:.1f}" y="{plot_bottom + 18}" font-size="11" text-anchor="middle">'
                   f'{_compact(t)}</text>')

    for i, c in enumerate(rows):
        cy = top + row_h * i + row_h / 2 - 6
        code, desc = LABELS.get(c, (c, ""))
        out.append(f'<text class="ink" x="24" y="{cy - 2}" font-size="13" font-weight="600">{escape(code)}</text>')
        out.append(f'<text class="ink2" x="24" y="{cy + 14}" font-size="11.5">{escape(desc)}</text>')
        right_end = max((ax(deltas[c][k]["ci_high"]) for k in ("judge", "judge2")
                         if c != baseline and deltas[c][k]), default=0)
        if c == baseline:
            out.append(f'<text class="ink2" x="{ax(0) + 8:.1f}" y="{cy + 4}" font-size="11.5">基线（差值 = 0）</text>')
        else:
            for key, offset, cls in (("judge", -7, "s1"), ("judge2", 7, "s2")):
                d = deltas[c][key]
                if not d:
                    continue
                y = cy + (offset if has2 else 0)
                x0, x1, xm = ax(d["ci_low"]), ax(d["ci_high"]), ax(d["mean_delta"])
                tip = (f'{code} − {baseline}（{"主评审" if key == "judge" else "第二评审"}）：{_signed(d["mean_delta"])}，'
                       f'95% 区间 [{_signed(d["ci_low"])}, {_signed(d["ci_high"])}]，n = {d["n"]}')
                out.append(f'<g><title>{escape(tip)}</title>'
                           f'<line class="{cls}l" x1="{x0:.1f}" y1="{y:.1f}" x2="{x1:.1f}" y2="{y:.1f}" stroke-width="2" '
                           f'stroke-linecap="round"/>')
                if key == "judge":
                    out.append(f'<circle class="{cls} ring" cx="{xm:.1f}" cy="{y:.1f}" r="5"/>')
                else:
                    out.append(f'<path class="{cls} ring" d="M{xm:.1f} {y - 6.5:.1f} l6.5 6.5 l-6.5 6.5 l-6.5 -6.5z"/>')
                out.append(f'<rect x="{min(x0, xm - 8):.1f}" y="{y - 8:.1f}" width="{max(x1, xm + 8) - min(x0, xm - 8):.1f}" '
                           f'height="16" fill="transparent"/></g>')
                if key == "judge":   # label the primary judge only; the README table has every value
                    out.append(f'<text class="ink2 num" x="{right_end + 8:.1f}" y="{y + 4:.1f}" font-size="11.5">'
                               f'{_signed(d["mean_delta"])}</text>')
        # tokens bar: <= 24px thick, 4px rounded data end, square at the baseline
        value = tokens[c]
        x_end, h = bx(value), 16
        r = min(4, max(0, x_end - b_x0))
        path = (f"M{b_x0} {cy - h / 2:.1f} H{x_end - r:.1f} Q{x_end:.1f} {cy - h / 2:.1f} {x_end:.1f} {cy - h / 2 + r:.1f} "
                f"V{cy + h / 2 - r:.1f} Q{x_end:.1f} {cy + h / 2:.1f} {x_end - r:.1f} {cy + h / 2:.1f} H{b_x0} Z")
        out.append(f'<g><title>{escape(f"{code}：平均每题 {value:,.0f} token")}</title><path class="bar" d="{path}"/></g>')
        out.append(f'<text class="ink2 num" x="{x_end + 6:.1f}" y="{cy + 4:.1f}" font-size="11.5">{_compact(round(value, -2))}</text>')

    out.append("</svg>")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="Agent 相对单次 RAG 的提升")
    parser.add_argument("--subtitle")
    args = parser.parse_args()
    summary = json.loads((Path(args.run_dir) / "summary.json").read_text(encoding="utf-8"))
    n = max(c["n"] for c in summary["conditions"].values())
    subtitle = args.subtitle or (f"{n} 道题，同一批题目配对比较；点是平均差值，横线是 95% bootstrap 区间；"
                                 f"主评审 deepseek-v4-pro，第二评审 deepseek-v4.1-flash")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(summary, args.title, subtitle), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
