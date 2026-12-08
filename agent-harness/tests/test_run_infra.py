"""Eval infrastructure: parallel workers, shared cooldown, run metadata guard, A1 prompt, shaping cap."""

import json
import threading

import pytest

from agent_harness.agent import Agent
from agent_harness.config import AgentConfig, load_config
from agent_harness.eval.dataset import Question
from agent_harness.eval.meta import MixedRunError, check_and_record
from agent_harness.eval.rejudge import rejudge
from agent_harness.eval.runner import EvalRunner
from agent_harness.llm.fake import ScriptedModel, tool_call
from agent_harness.llm.schema import ModelResponse, RateLimitError
from agent_harness.prompts import AGENT_SYSTEM, AGENT_SYSTEM_SEARCH_ONLY
from agent_harness.runtime.budget import CostLedger
from agent_harness.tools.registry import ToolRegistry

DOC = "lc/text_splitter.py_0_900"


def _question(qid):
    return Question(qid, "t", f"How to split text? ({qid})", "ref", (frozenset({DOC}),))


class ParallelSession:
    """Every runner gets its own scripted model, so runs are independent across threads."""

    def __init__(self, tools):
        self.registry = ToolRegistry(tools)
        self.judge_model = ScriptedModel(['{"score": 3, "covered": [], "reason": "good"}'] * 50)
        self.ledger = CostLedger()
        self.active, self.peak = 0, 0
        self._lock = threading.Lock()
        self.barrier = threading.Barrier(2, timeout=5)

    def runner(self, condition, trace_dir=None):
        session = self

        def slow_search(messages, tools):
            with session._lock:
                session.active += 1
                session.peak = max(session.peak, session.active)
            try:
                session.barrier.wait()   # both workers must be inside a run at the same time
            except threading.BrokenBarrierError:
                pass
            with session._lock:
                session.active -= 1
            return ModelResponse(content="", tool_calls=[tool_call("hybrid_search", "c", query="split text")])

        model = ScriptedModel([slow_search, f"Use RecursiveCharacterTextSplitter [doc:{DOC}]"])
        return Agent(model, self.registry, AgentConfig(), trace_dir=trace_dir, name=condition)


def test_parallel_workers_record_every_run_once(retrieval_tools, tmp_path):
    session = ParallelSession(retrieval_tools)
    questions = {f"q{i}": _question(f"q{i}") for i in range(4)}
    runner = EvalRunner(session, questions, tmp_path, workers=2, sleep=lambda s: None)
    summary = runner.run(list(questions), ["A2"])
    rows = [json.loads(l) for l in (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["completed"] == 4 and summary["stopped"] is None
    assert sorted(r["qid"] for r in rows) == ["q0", "q1", "q2", "q3"]
    assert all(r["status"] == "answered" and r["judge_score"] == 3 for r in rows)
    assert session.peak == 2   # really ran two at once
    assert len({r["trace_path"] for r in rows}) == 4


def test_rate_limit_seen_during_a_cooldown_shares_it(tmp_path):
    clock = [100.0]
    runner = EvalRunner(session=None, questions={}, out_dir=tmp_path, cooldown_seconds=60, max_cooldowns=1)
    runner._clock = lambda: clock[0]
    calls = {"a": 0, "b": 0}

    def flaky(key):
        def fn():
            calls[key] += 1
            if calls[key] == 1:
                raise RateLimitError("rate limited", 5, 403, "body")
            return key
        return fn

    sleeping = []

    def sleep(seconds):
        if sleeping:           # nested waits of worker b: no time passes in this test
            return
        sleeping.append(seconds)
        # a second worker, whose request was already in flight, hits the limit during the first cooldown
        assert runner._with_cooldown("b", flaky("b")) == "b"

    runner.sleep = sleep
    assert runner._with_cooldown("a", flaky("a")) == "a"
    assert runner.cooldowns_used == 1 and runner._paused_until == 0.0   # one shared cooldown, then cleared
    events = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(events) == 1


def test_run_meta_refuses_to_mix_versions(tmp_path):
    config = load_config()
    check_and_record(tmp_path, config, ["A2"])
    check_and_record(tmp_path, config, ["A2"])   # same configuration resumes fine
    changed = load_config(overrides={"agent.max_steps": 9})
    with pytest.raises(MixedRunError, match="agent"):
        check_and_record(tmp_path, changed, ["A2"])
    meta = check_and_record(tmp_path, changed, ["A2"], allow_mixed=True)
    assert meta["invocations"][-1]["mixed"] == ["agent"] and len(meta["invocations"]) == 3
    assert "api_key" not in json.dumps(meta).lower().replace("api_key_env", "")


def test_run_meta_notes_records_that_predate_it(tmp_path):
    (tmp_path / "records.jsonl").write_text('{"condition": "R0", "qid": "q"}\n', encoding="utf-8")
    assert check_and_record(tmp_path, load_config(), ["A2"])["records_before_metadata"] == 1


def test_a1_prompt_names_only_its_tool():
    assert "hybrid_search" in AGENT_SYSTEM_SEARCH_ONLY
    assert "read_evidence" not in AGENT_SYSTEM_SEARCH_ONLY and "exact_lookup" not in AGENT_SYSTEM_SEARCH_ONLY
    assert "read_evidence" in AGENT_SYSTEM and "exact_lookup" in AGENT_SYSTEM


def test_shaping_cap_sits_above_typical_results():
    assert AgentConfig().tool_result_max_tokens == 3000
    assert load_config("configs/88token.json").agent.tool_result_max_tokens == 3000


def test_rejudge_can_be_limited_to_conditions(tmp_path):
    rows = [{"condition": c, "qid": "q1", "answer": "a [doc:x]", "judge_score": 1, "nugget_recall": None}
            for c in ("R0", "A2")]
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    judge = ScriptedModel(['{"score": 3, "covered": [], "reason": "ok"}'])
    summary = rejudge(tmp_path, {"q1": _question("q1")}, judge, mode="all", conditions=["R0"])
    after = [json.loads(l) for l in (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["rejudged"] == 1 and after[0]["judge_score"] == 3 and after[1]["judge_score"] == 1


def test_shared_pacer_survives_many_threads(tmp_path):
    from agent_harness.runtime.pacing import Pacer

    state = tmp_path / "pacing.json"
    pacers = [Pacer(0.0, state) for _ in range(2)]   # e.g. agent and judge clients sharing one state file
    errors = []

    def hammer(pacer):
        for _ in range(300):
            try:
                pacer.wait_turn()
            except Exception as exc:  # noqa: BLE001 - any failure fails the test
                errors.append(exc)

    # 16 threads x 300 reproduced the Windows PermissionError on the lock file before the fix
    threads = [threading.Thread(target=hammer, args=(pacers[i % 2],)) for i in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == [] and not (tmp_path / "pacing.json.lock").exists()


def test_second_judge_is_stored_beside_the_primary_and_reported(tmp_path):
    from agent_harness.eval.report import build_report, render_markdown

    rows = []
    for i, (cond, s1) in enumerate([("R0", 1), ("A2", 3)] * 3):
        rows.append({"condition": cond, "qid": f"q{i // 2}", "status": "answered", "answer": "a [doc:x]",
                     "judge_score": s1, "nugget_recall": s1 / 3, "tool_calls": [], "metrics": {},
                     "input_tokens": 0, "output_tokens": 0})
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    q = Question("q", "t", "b", "ref", nuggets=(frozenset(), frozenset()), nugget_texts=("p1", "p2"))
    verdicts = ['{"score": 1, "covered": [], "reason": "weak"}', '{"score": 2, "covered": [1, 2], "reason": "ok"}'] * 3
    judge = ScriptedModel(verdicts)
    summary = rejudge(tmp_path, {f"q{i}": q for i in range(3)}, judge, mode="failed", target="judge2",
                      judge_name="flash")
    after = [json.loads(l) for l in (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["rejudged"] == 6
    assert [r["judge_score"] for r in after] == [1, 3] * 3                 # primary untouched
    assert [r["judge2_score"] for r in after] == [1, 2] * 3
    assert after[1]["nugget_recall2"] == 1.0 and after[1]["judge2_model"] == "flash"
    # a second pass in "failed" mode has nothing left to do
    assert rejudge(tmp_path, {f"q{i}": q for i in range(3)}, judge, target="judge2")["rejudged"] == 0
    report = build_report(after)
    assert report["paired"]["A2 - R0"]["nugget_recall2"]["mean_delta"] == 1.0
    assert report["agreement"]["n"] == 6 and report["agreement"]["score_spearman"] == 1.0
    assert report["agreement"]["score_exact"] == 0.5 and report["agreement"]["judge2_model"] == "flash"
    md = render_markdown(report)
    assert "judge 2" in md and "## Judge agreement" in md


def test_report_without_second_judge_has_no_extra_rows():
    from agent_harness.eval.report import build_report, render_markdown

    row = {"condition": "R0", "qid": "q", "status": "answered", "judge_score": 2, "nugget_recall": 0.5,
           "tool_calls": [], "metrics": {}, "input_tokens": 0, "output_tokens": 0}
    report = build_report([row, dict(row, condition="A2")])
    assert report["agreement"] is None and "nugget_recall2" not in report["metrics"]
    assert "judge 2" not in render_markdown(report)


def test_ablation_conditions_are_wired(retrieval_tools):
    from agent_harness.baseline import SingleShotRAG
    from agent_harness.session import CONDITIONS, Session

    session = Session.__new__(Session)          # no MCP processes: inject the in-process tools
    session.config = load_config("configs/88token.json")
    session.model = ScriptedModel([])
    session.registry = ToolRegistry(retrieval_tools)
    session.domain = None
    wide = session.runner("R0-wide")
    assert isinstance(wide, SingleShotRAG) and (wide.top_k, wide.pack_tokens) == (20, 12000)
    tight = session.runner("A2-tight")
    assert tight.config.context_budget_tokens == 8000 and tight.config.context_management
    assert session.runner("A2").config.context_budget_tokens == 24000
    assert {"R0-wide", "A2-tight"} <= set(CONDITIONS)


def test_tight_budget_masks_old_tool_results(retrieval_tools):
    script = [ModelResponse(content="", tool_calls=[tool_call("hybrid_search", f"c{i}", query=q)])
              for i, q in enumerate(["split text", "memory", "faiss save", "json loader"])]
    script.append(f"Use RecursiveCharacterTextSplitter [doc:{DOC}]")
    model = ScriptedModel(script)
    cfg = AgentConfig(context_budget_tokens=900, tool_result_max_tokens=3000)
    result = Agent(model, ToolRegistry(retrieval_tools), cfg).run("split text?")
    assert result.status == "answered" and result.compactions >= 1
    last = model.requests[-1]["messages"]
    assert any(str(m.get("content", "")).startswith("[compacted") for m in last if m.get("role") == "tool")


def test_pacer_survives_a_refused_state_rename(tmp_path, monkeypatch):
    """TEST150 lost one run to WinError 5 on the state-file rename (another program had it open).
    The pacer retries, and if Windows keeps refusing, it paces from memory instead of failing the call."""
    from pathlib import Path
    from agent_harness.runtime.pacing import Pacer

    real_replace = Path.replace
    refusals = {"left": 3}

    def flaky_replace(self, target):
        if refusals["left"] > 0:
            refusals["left"] -= 1
            raise PermissionError(5, "Access is denied")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    sleeps = []
    pacer = Pacer(1.0, tmp_path / "pacing.json", clock=lambda: 100.0, sleep=sleeps.append)
    pacer.wait_turn()
    assert refusals["left"] == 0 and pacer.save_failures == 0
    assert json.loads((tmp_path / "pacing.json").read_text())["next_start"] == 101.0

    refusals["left"] = 10_000                       # Windows never lets go
    assert pacer.wait_turn() == 1.0                 # still paced, from memory
    assert pacer.save_failures == 1 and pacer._state["next_start"] == 102.0


def test_a_crashed_run_is_a_missing_value_in_every_metric():
    from agent_harness.eval.report import _value, build_report
    ok = {"qid": "q1", "condition": "A2", "status": "answered", "input_tokens": 900, "output_tokens": 100,
          "judge_score": 3, "nugget_recall": 1.0, "metrics": {"coverage@10": 1.0}, "seen_coverage": 1.0}
    crashed = {"qid": "q2", "condition": "A2", "status": "harness_error", "error": "PermissionError",
               "judge_score": None, "nugget_recall": None, "metrics": {"coverage@10": 0.0}, "seen_coverage": 0.0}
    for metric in ("total_tokens", "coverage@10", "seen_coverage", "model_calls", "nugget_recall"):
        assert _value(crashed, metric) is None
    from agent_harness.eval.rejudge import needs_rejudge
    assert not needs_rejudge(crashed, "all", "judge2") and needs_rejudge(ok, "all", "judge2")
    means = build_report([ok, crashed])["conditions"]["A2"]["means"]
    assert means["total_tokens"] == 1000.0 and means["coverage@10"] == 1.0   # not halved by the crash
