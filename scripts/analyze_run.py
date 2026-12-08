"""Tables for a results write-up, from a finished eval run. Standard library only (plus this package).

    python scripts/analyze_run.py runs/test150 -c configs/88token.json > runs/test150/analysis.md

Prints Markdown: means for both judges, paired differences with 95% bootstrap intervals, win/tie/loss,
cost (tokens, calls, credits within this run), behaviour (tools, stop reasons, compaction, guards),
and every question where A2 scored below R0, with the judges' reasons, for manual failure analysis.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_harness.config import load_config  # noqa: E402
from agent_harness.eval.dataset import load_questions  # noqa: E402
from agent_harness.eval.report import _paired, _value, judge_agreement, load_records  # noqa: E402

ORDER = ["D0", "R0", "R0-wide", "A1", "A2", "A2-tight", "A2-ctx"]
PAIRS = [("D0", "R0"), ("D0", "A2"), ("R0", "A2"), ("R0", "A1"), ("R0", "A2-tight"), ("R0", "R0-wide"),
         ("R0-wide", "A2"), ("A2", "A1"), ("A2", "A2-tight")]


def _fmt(x: float | None, digits: int = 3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def _signed(x: float, digits: int = 3) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


def _ci(d: dict, digits: int = 3) -> str:
    if not d or not d.get("n"):
        return "—"
    return f"{_signed(d['mean_delta'], digits)} [{_signed(d['ci_low'], digits)}, {_signed(d['ci_high'], digits)}]"


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def _wtl(base: dict, other: dict, qids: list[str], metric: str) -> str:
    win = tie = loss = 0
    for q in qids:
        a, b = _value(base[q], metric), _value(other[q], metric)
        if a is None or b is None:
            continue
        if b > a + 1e-9:
            win += 1
        elif b < a - 1e-9:
            loss += 1
        else:
            tie += 1
    return f"{win} / {tie} / {loss}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("-c", "--config")
    parser.add_argument("--losses-limit", type=int, default=40)
    args = parser.parse_args()

    records = load_records(args.run_dir)
    by: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in records:
        by[r["condition"]][r["qid"]] = r
    conds = [c for c in ORDER if c in by] + [c for c in by if c not in ORDER]
    common = sorted(set.intersection(*(set(by[c]) for c in conds)))
    has2 = any(isinstance(r.get("judge2_score"), (int, float)) for r in records)
    questions = {}
    if args.config:
        try:
            questions = load_questions(load_config(args.config).eval.queries_path)
        except Exception as exc:   # titles are a convenience
            print(f"<!-- questions unavailable: {exc} -->")

    out = [f"# Analysis of `{args.run_dir}`", "",
           f"{len(records)} records, {len(common)} questions answered under all of: {', '.join(conds)}.", ""]

    # ---------------------------------------------------------------- quality
    out += ["## Answer quality (means over all questions)", "",
            "| metric | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    metrics = [("nugget_recall", "nugget recall (judge 1)"), ("judge", "score 0–3 (judge 1)")]
    if has2:
        metrics += [("nugget_recall2", "nugget recall (judge 2)"), ("judge2", "score 0–3 (judge 2)")]
    metrics += [("seen_coverage", "evidence seen → nugget coverage"), ("cited_coverage", "evidence cited → nugget coverage")]
    for m, label in metrics:
        out.append(f"| {label} | " + " | ".join(_fmt(_mean(_value(by[c][q], m) for q in common)) for c in conds) + " |")
    fails = [sum(1 for q in common if by[c][q].get("judge_score") is None) for c in conds]
    out.append("| judge 1 failures | " + " | ".join(str(f) for f in fails) + " |")
    if has2:
        fails2 = [sum(1 for q in common if by[c][q].get("judge2_score") is None) for c in conds]
        out.append("| judge 2 failures | " + " | ".join(str(f) for f in fails2) + " |")
    out.append("")

    # ---------------------------------------------------------------- paired
    out += ["## Paired differences (95% bootstrap CI) and win / tie / loss on nugget recall", "",
            "| comparison | nugget recall, judge 1 | W/T/L | nugget recall, judge 2 | W/T/L | score 0–3, judge 1 |",
            "|---|---|---|---|---|---|"]
    for base, other in PAIRS:
        if base not in by or other not in by:
            continue
        b, o = by[base], by[other]
        row = [f"{other} − {base}", _ci(_paired(b, o, common, "nugget_recall")),
               _wtl(b, o, common, "nugget_recall")]
        if has2:
            row += [_ci(_paired(b, o, common, "nugget_recall2")), _wtl(b, o, common, "nugget_recall2")]
        else:
            row += ["—", "—"]
        row.append(_ci(_paired(b, o, common, "judge"), 2))
        out.append("| " + " | ".join(row) + " |")
    out.append("")
    if has2:
        agreement = judge_agreement(records)
        if agreement:
            out += ["## Judge agreement", "",
                    f"n = {agreement['n']}; score Spearman {agreement['score_spearman']}, exact {agreement['score_exact']:.0%}, "
                    f"within 1 point {agreement['score_within_1']:.0%}; nugget recall Pearson "
                    f"{agreement['nugget_recall_pearson']}; mean score {agreement['mean_score'][0]} vs "
                    f"{agreement['mean_score'][1]}.", ""]

    # ---------------------------------------------------------------- cost
    out += ["## Cost per question (credits comparable only within this run)", "",
            "| | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for field, label, digits in (("model_calls", "model calls", 2), ("input_tokens", "input tokens", 0),
                                 ("output_tokens", "output tokens", 0), ("latency_seconds", "model latency (s)", 1),
                                 ("cost", "credits", 2)):
        out.append(f"| {label} | " + " | ".join(
            _fmt(_mean(by[c][q].get(field) for q in common), digits) for c in conds) + " |")
    out.append("| total tokens | " + " | ".join(
        _fmt(_mean(_value(by[c][q], "total_tokens") for q in common), 0)
        for c in conds) + " |")
    out.append("")

    # ---------------------------------------------------------------- behaviour
    out += ["## Behaviour", "", "| | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    out.append("| status | " + " | ".join(
        ", ".join(f"{k} {v}" for k, v in Counter(by[c][q]["status"] for q in common).most_common()) for c in conds) + " |")
    out.append("| stop reason | " + " | ".join(
        ", ".join(f"{k} {v}" for k, v in Counter(by[c][q].get("stop_reason") for q in common).most_common())
        for c in conds) + " |")
    out.append("| tool calls / question | " + " | ".join(
        _fmt(_mean(len(by[c][q].get("tool_calls", [])) for q in common), 2) for c in conds) + " |")
    out.append("| tool mix | " + " | ".join(
        ", ".join(f"{k} {v}" for k, v in Counter(t for q in common for t in by[c][q].get("tool_calls", [])).most_common())
        or "—" for c in conds) + " |")
    for field, label in (("compactions", "runs with compaction"), ("retrieve_nudges", "retrieve-first nudges"),
                         ("repairs", "citation repairs"), ("duplicate_calls", "runs with duplicate calls")):
        out.append(f"| {label} | " + " | ".join(
            str(sum(1 for q in common if (by[c][q].get(field) or 0) > 0)) for c in conds) + " |")
    out.append("| mean compactions (runs that compacted) | " + " | ".join(
        _fmt(_mean(by[c][q]["compactions"] for q in common if (by[c][q].get("compactions") or 0) > 0), 2)
        for c in conds) + " |")
    out.append("")

    # ---------------------------------------------------------------- losses
    if "A2" in by and "R0" in by:
        losses = [q for q in common if (_value(by["A2"][q], "nugget_recall") is not None
                                        and _value(by["R0"][q], "nugget_recall") is not None
                                        and by["A2"][q]["nugget_recall"] < by["R0"][q]["nugget_recall"] - 1e-9)]
        losses.sort(key=lambda q: by["A2"][q]["nugget_recall"] - by["R0"][q]["nugget_recall"])
        out += [f"## Questions where A2 scored below R0 (judge 1): {len(losses)}", ""]
        for q in losses[: args.losses_limit]:
            a2, r0 = by["A2"][q], by["R0"][q]
            title = questions[q].title if q in questions else ""
            j2 = (f"; judge 2: R0 {_fmt(r0.get('nugget_recall2'), 2)} → A2 {_fmt(a2.get('nugget_recall2'), 2)}"
                  if has2 else "")
            out += [f"### {q} — {title}",
                    f"- nugget recall R0 {r0['nugget_recall']:.2f} → A2 {a2['nugget_recall']:.2f}{j2}",
                    f"- A2: status {a2['status']}, stop {a2.get('stop_reason')}, tools {a2.get('tool_calls')}, "
                    f"seen coverage {_fmt(a2.get('seen_coverage'), 2)} (R0 {_fmt(r0.get('seen_coverage'), 2)})",
                    f"- judge on A2: {str(a2.get('judge_reason', ''))[:400]}",
                    f"- judge on R0: {str(r0.get('judge_reason', ''))[:300]}",
                    f"- trace: `{a2.get('trace_path')}`", ""]
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
