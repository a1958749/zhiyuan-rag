"""The README figure and the results-analysis script: they run on a small run directory and stay readable."""

import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from agent_harness.eval.report import write_report

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_dir(tmp_path):
    """Six questions x three conditions, both judges, so the report has paired rows and agreement."""
    records = []
    plan = {"R0": ([0.5, 0.5, 1.0, 0.0, 0.5, 1.0], 8000, 1),
            "A2": ([1.0, 0.5, 1.0, 0.5, 1.0, 1.0], 26000, 4),
            "R0-wide": ([0.5, 1.0, 1.0, 0.0, 0.5, 1.0], 19000, 1)}
    for condition, (recalls, tokens, calls) in plan.items():
        for i, recall in enumerate(recalls):
            records.append({"condition": condition, "qid": f"q{i}", "status": "answered", "answer": "x",
                            "nugget_recall": recall, "judge_score": round(recall * 3),
                            "nugget_recall2": max(0.0, recall - 0.25), "judge2_score": max(0, round(recall * 3) - 1),
                            "judge_reason": "ok", "seen_coverage": recall, "read_coverage": recall,
                            "cited_coverage": recall, "metrics": {"coverage@10": recall},
                            "model_calls": calls, "input_tokens": tokens - 500, "output_tokens": 500,
                            "latency_seconds": 10.0, "cost": 1.0, "tool_calls": ["hybrid_search"] * (calls - 1),
                            "stop_reason": "final_answer", "compactions": 0, "retrieve_nudges": 0, "repairs": 0,
                            "duplicate_calls": 0, "trace_path": f"traces/{condition}/q{i}.jsonl"})
    run = tmp_path / "run"
    run.mkdir()
    (run / "records.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    write_report(run)
    return run


def test_plot_writes_a_well_formed_svg_whose_axes_cover_the_data(tmp_path):
    plot = _load("plot_results")
    summary = json.loads((_run_dir(tmp_path) / "summary.json").read_text(encoding="utf-8"))
    svg = plot.render(summary, "标题", "副标题")
    root = ET.fromstring(svg)                                   # parses: no broken markup
    texts = [t.text or "" for t in root.iter("{http://www.w3.org/2000/svg}text")]
    assert {"A2", "R0-wide", "R0"} <= set(texts) and "第二评审（另一模型）" in texts
    assert "@media (prefers-color-scheme: dark)" in svg         # follows the viewer's theme
    assert plot._ticks(0, 27_900, 4)[-1] >= 27_900               # the last tick covers the longest bar
    assert plot._ticks(-0.02, 0.31)[0] <= -0.02 and plot._ticks(-0.02, 0.31)[-1] >= 0.31


def test_analysis_prints_paired_rows_costs_and_losses(tmp_path, capsys, monkeypatch):
    analyze = _load("analyze_run")
    run = _run_dir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["analyze_run.py", str(run)])
    assert analyze.main() == 0
    out = capsys.readouterr().out
    assert "| A2 − R0 |" in out and "| A2 − R0-wide |" in out
    assert "## Judge agreement" in out and "| total tokens |" in out
    assert "## Questions where A2 scored below R0 (judge 1): 0" in out
