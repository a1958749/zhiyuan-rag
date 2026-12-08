"""Aggregate records into a paired comparison report (summary.json + report.md)."""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .metrics import bootstrap_paired

PAIRED_METRICS = [
    ("seen_coverage", "evidence seen incl. search previews -> nugget coverage"),
    ("read_coverage", "evidence read in full -> nugget coverage"),
    ("cited_coverage", "evidence cited -> nugget coverage"),
    ("nugget_recall", "answer nugget recall (judge)"),
    ("coverage@10", "coverage@10 (first 10 distinct docs)"),
    ("judge", "judge score 0-3 (failed runs = 0)"),
    ("model_calls", "model calls"),
    ("total_tokens", "total tokens"),
    ("latency_seconds", "model latency (s)"),
    ("cost", "provider-reported cost per question (excl. judge)"),
]
# shown only when a second judge graded the run (rejudge --as judge2 / eval.second_judge_model)
SECOND_JUDGE_METRICS = [
    ("nugget_recall2", "answer nugget recall (judge 2)"),
    ("judge2", "judge 2 score 0-3 (failed runs = 0)"),
]


def load_records(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.is_dir():
        path = path / "records.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# A judge call that failed (unparseable reply, judge disabled, no nuggets) is a missing value, not a 0:
# it says nothing about the answer. Failed runs still score 0 because the judge short-circuits them to 0.
JUDGED_METRICS = {"judge": "judge_score", "nugget_recall": "nugget_recall",
                  "judge2": "judge2_score", "nugget_recall2": "nugget_recall2"}


def _value(record: dict, metric: str) -> float | None:
    if record.get("status") == "harness_error":   # the run crashed: a missing value for every metric, not a zero
        return None
    if metric in JUDGED_METRICS:
        value = record.get(JUDGED_METRICS[metric])
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    if metric == "total_tokens":
        return float(record.get("input_tokens", 0) + record.get("output_tokens", 0))
    if metric.startswith("coverage@") or metric.startswith("recall@") or metric == "mrr":
        return float(record.get("metrics", {}).get(metric, 0.0))
    return float(record.get(metric, 0.0) or 0.0)


def _mean(values: list[float | None]) -> float:
    present = [v for v in values if v is not None]
    return statistics.fmean(present) if present else 0.0


def _paired(base: dict, other: dict, qids: list[str], metric: str) -> dict:
    pairs = [(_value(base[q], metric), _value(other[q], metric)) for q in qids]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pairs:  # e.g. a --no-judge run
        return {"mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    return bootstrap_paired([a for a, _ in pairs], [b for _, b in pairs])


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2
        i = j + 1
    return ranks


def _pearson(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    va = sum((x - ma) ** 2 for x in a) ** 0.5
    vb = sum((y - mb) ** 2 for y in b) ** 0.5
    if not va or not vb:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb)


def judge_agreement(records: list[dict]) -> dict | None:
    """How well the primary and second judge agree, over records both graded."""
    both = [r for r in records if isinstance(r.get("judge_score"), (int, float))
            and isinstance(r.get("judge2_score"), (int, float))]
    if not both:
        return None
    s1, s2 = [float(r["judge_score"]) for r in both], [float(r["judge2_score"]) for r in both]
    nug = [(float(r["nugget_recall"]), float(r["nugget_recall2"])) for r in both
           if isinstance(r.get("nugget_recall"), (int, float)) and isinstance(r.get("nugget_recall2"), (int, float))]
    spearman = _pearson(_ranks(s1), _ranks(s2))
    nugget_r = _pearson([a for a, _ in nug], [b for _, b in nug]) if nug else None
    return {"n": len(both), "judge2_model": next((r.get("judge2_model") for r in both if r.get("judge2_model")), None),
            "score_spearman": round(spearman, 3) if spearman is not None else None,
            "score_exact": round(sum(a == b for a, b in zip(s1, s2)) / len(both), 3),
            "score_within_1": round(sum(abs(a - b) <= 1 for a, b in zip(s1, s2)) / len(both), 3),
            "nugget_recall_pearson": round(nugget_r, 3) if nugget_r is not None else None,
            "mean_score": [round(statistics.fmean(s1), 3), round(statistics.fmean(s2), 3)]}


def build_report(records: list[dict], baseline: str = "R0") -> dict:
    by_condition: dict[str, dict[str, dict]] = defaultdict(dict)
    for record in records:
        by_condition[record["condition"]][record["qid"]] = record
    has_judge2 = any(isinstance(r.get("judge2_score"), (int, float)) for r in records)
    metrics = PAIRED_METRICS + (SECOND_JUDGE_METRICS if has_judge2 else [])
    summary: dict = {"conditions": {}, "paired": {}, "metrics": [m for m, _ in metrics],
                     "agreement": judge_agreement(records) if has_judge2 else None}
    for condition, rows in by_condition.items():
        values = list(rows.values())
        tools = Counter(name for r in values for name in r.get("tool_calls", []))
        judged = [r["judge_score"] for r in values if isinstance(r.get("judge_score"), (int, float))]
        summary["conditions"][condition] = {
            "n": len(values),
            "status": dict(Counter(r["status"] for r in values)),
            "means": {m: round(_mean([_value(r, m) for r in values]), 6) for m, _ in metrics},
            "judge_mean_answered_only": round(_mean(judged), 4) if judged else None,
            "judge_unparsed": sum(1 for r in values if r.get("judge_score") is None),
            "mean_tool_calls": round(_mean([len(r.get("tool_calls", [])) for r in values]), 3),
            "tool_usage": dict(tools),
            "mean_wait_seconds": round(_mean([r.get("wait_seconds", 0.0) for r in values]), 2),
            "stop_reasons": dict(Counter(r.get("stop_reason", "") for r in values)),
        }
    if baseline in by_condition:
        for condition, rows in by_condition.items():
            if condition == baseline:
                continue
            shared = sorted(set(rows) & set(by_condition[baseline]))
            if not shared:
                continue
            summary["paired"][f"{condition} - {baseline}"] = {
                metric: {k: round(v, 6) if isinstance(v, float) else v
                         for k, v in _paired(by_condition[baseline], rows, shared, metric).items()}
                for metric, _ in metrics}
    return summary


def render_markdown(summary: dict) -> str:
    lines = ["# Evaluation report", ""]
    conditions = list(summary["conditions"])
    labels = dict(PAIRED_METRICS + SECOND_JUDGE_METRICS)
    shown = [(m, labels[m]) for m in summary.get("metrics", [m for m, _ in PAIRED_METRICS])]
    lines += ["| metric | " + " | ".join(conditions) + " |", "|---|" + "---|" * len(conditions)]
    for metric, label in shown:
        lines.append(f"| {label} | " + " | ".join(
            f"{summary['conditions'][c]['means'][metric]:.3f}" for c in conditions) + " |")
    lines.append("| mean tool calls | " + " | ".join(
        f"{summary['conditions'][c]['mean_tool_calls']:.2f}" for c in conditions) + " |")
    lines.append("| n | " + " | ".join(str(summary["conditions"][c]["n"]) for c in conditions) + " |")
    lines.append("| judge failures (excluded from judged metrics) | " + " | ".join(
        str(summary["conditions"][c]["judge_unparsed"]) for c in conditions) + " |")
    lines += ["", "## Status", ""]
    for c in conditions:
        lines.append(f"- **{c}**: {summary['conditions'][c]['status']} · tools {summary['conditions'][c]['tool_usage']}")
    if summary["paired"]:
        lines += ["", "## Paired differences (95% bootstrap CI)", "",
                  "| comparison | metric | Δ mean | 95% CI | n |", "|---|---|---|---|---|"]
        for comparison, metrics in summary["paired"].items():
            for metric, label in shown:
                m = metrics[metric]
                flag = "" if m["ci_low"] <= 0 <= m["ci_high"] else " *"
                lines.append(f"| {comparison} | {label} | {m['mean_delta']:+.3f}{flag} | "
                             f"[{m['ci_low']:+.3f}, {m['ci_high']:+.3f}] | {m['n']} |")
        lines += ["", "* = interval excludes zero."]
    agreement = summary.get("agreement")
    if agreement:
        lines += ["", "## Judge agreement", "",
                  f"Primary judge vs judge 2 ({agreement['judge2_model'] or 'second judge'}) on {agreement['n']} "
                  f"records: score Spearman {agreement['score_spearman']}, exact {agreement['score_exact']:.0%}, "
                  f"within 1 point {agreement['score_within_1']:.0%}, nugget recall Pearson "
                  f"{agreement['nugget_recall_pearson']}; mean score {agreement['mean_score'][0]} vs "
                  f"{agreement['mean_score'][1]}."]
    return "\n".join(lines) + "\n"


def write_report(run_dir: str | Path, baseline: str = "R0") -> dict:
    run_dir = Path(run_dir)
    summary = build_report(load_records(run_dir), baseline)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (run_dir / "report.md").write_text(render_markdown(summary), encoding="utf-8")
    return summary
