import json

import pytest

from agent_harness.agent import Agent
from agent_harness.baseline import SingleShotRAG
from agent_harness.config import AgentConfig
from agent_harness.eval.dataset import Question
from agent_harness.eval.judge import judge_answer, parse_judgement
from agent_harness.eval.metrics import bootstrap_paired, ranked_metrics, set_coverage
from agent_harness.eval.report import build_report, render_markdown
from agent_harness.eval.runner import EvalRunner
from agent_harness.llm.fake import ScriptedModel, tool_call
from agent_harness.llm.schema import ModelResponse, RateLimitError
from agent_harness.replay import replay_trace
from agent_harness.runtime.budget import CostLedger
from agent_harness.tools.registry import ToolRegistry

Q = Question("q1", "Split text", "How to split?", "Use RecursiveCharacterTextSplitter.",
             nuggets=(frozenset({"lc/text_splitter.py_0_900"}), frozenset({"lc/docs/splitters.mdx_0_700", "zz"})))


def test_ranked_and_set_metrics():
    m = ranked_metrics(["x", "lc/docs/splitters.mdx_0_700", "lc/text_splitter.py_0_900"], Q, ks=(1, 3))
    assert m["coverage@1"] == 0 and m["coverage@3"] == 1.0
    assert m["mrr"] == pytest.approx(0.5)
    assert set_coverage(["lc/text_splitter.py_0_900"], Q) == 0.5


def test_bootstrap_paired_sign():
    result = bootstrap_paired([0.0] * 30, [1.0] * 30)
    assert result["mean_delta"] == 1.0 and result["ci_low"] == 1.0


def test_judge_parsing_and_abstention_short_circuit():
    assert parse_judgement('ok {"score": 2, "reason": "fine"}')["score"] == 2
    with pytest.raises(ValueError):
        parse_judgement('{"score": 7}')
    model = ScriptedModel([])
    assert judge_answer(model, Q, "no idea [INSUFFICIENT_EVIDENCE]") == {
        "score": 0, "reason": "empty or abstained", "called": False, "covered": [],
        "nugget_recall": 0.0 if Q.nugget_texts else None}
    assert model.requests == []


def test_baseline_packs_and_cites(retrieval_tools):
    model = ScriptedModel([lambda messages, tools: ModelResponse(
        content="Use it [doc:lc/text_splitter.py_0_900]" if "lc/text_splitter.py_0_900" in messages[1]["content"]
        else "x [INSUFFICIENT_EVIDENCE]")])
    result = SingleShotRAG(model, ToolRegistry(retrieval_tools), top_k=5, pack_tokens=1000).run(
        "RecursiveCharacterTextSplitter chunk_size")
    assert result.status == "answered" and len(result.evidence_order) == 5
    assert model.requests[0]["tools"] is None


class FakeSession:
    def __init__(self, tools, scripts):
        self.registry = ToolRegistry(tools)
        self.scripts = scripts
        self.judge_model = ScriptedModel(['{"score": 3, "reason": "good"}'] * 20)
        self.ledger = CostLedger()

    def runner(self, condition, trace_dir=None):
        return Agent(self.scripts[condition], self.registry, AgentConfig(), trace_dir=trace_dir, name=condition)


def _answering_model(n):
    script = []
    for _ in range(n):
        script += [ModelResponse(content="", tool_calls=[tool_call("hybrid_search", "c", query="split text")]),
                   "Use RecursiveCharacterTextSplitter [doc:lc/text_splitter.py_0_900]"]
    return ScriptedModel(script)


def test_runner_cooldown_resume_and_report(retrieval_tools, tmp_path):
    flaky = _answering_model(2)
    original = flaky.complete
    state = {"raised": False}

    def complete(*a, **k):
        if not state["raised"]:
            state["raised"] = True
            raise RateLimitError("rate limited (HTTP 403)", 5, 403, "rate_limit_error")
        return original(*a, **k)

    flaky.complete = complete
    session = FakeSession(retrieval_tools, {"A2": flaky, "A1": _answering_model(2)})
    questions = {"q1": Q, "q2": Question("q2", "t", "b", "ref", (frozenset({"lc/text_splitter.py_0_900"}),))}
    slept = []
    runner = EvalRunner(session, questions, tmp_path, cooldown_seconds=7, sleep=slept.append)
    summary = runner.run(["q1"], ["A1", "A2"])
    assert slept == [7] and summary["completed"] == 2 and summary["stopped"] is None
    rows = [json.loads(l) for l in (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["condition"] for r in rows] == ["A1", "A2"]
    assert rows[0]["judge_score"] == 3 and rows[0]["metrics"]["coverage@10"] == 1.0
    # resume: q1 skipped, only q2 runs
    summary = runner.run(["q1", "q2"], ["A1", "A2"])
    assert summary["completed"] == 4
    report = build_report([json.loads(l) for l in (tmp_path / "records.jsonl").read_text(
        encoding="utf-8").splitlines()], baseline="A1")
    assert "A2 - A1" in report["paired"]
    assert "Paired differences" in render_markdown(report)


def test_replay_matches_recorded_run(retrieval_tools, tmp_path):
    model = ScriptedModel([
        ModelResponse(content="", tool_calls=[tool_call("hybrid_search", "c1", query="memory")]),
        ModelResponse(content="", tool_calls=[tool_call("read_evidence", "c2", doc_id="lc/docs/memory.mdx_0_600")]),
        "ConversationBufferMemory [doc:lc/docs/memory.mdx_0_600]",
    ])
    result = Agent(model, ToolRegistry(retrieval_tools), AgentConfig(), trace_dir=str(tmp_path)).run("memory?")
    replay = replay_trace(result.trace_path)
    assert replay["matched"], replay


def test_judge_nugget_recall_and_long_r0_query(retrieval_tools):
    from agent_harness.baseline import SingleShotRAG
    from agent_harness.eval.dataset import Question
    from agent_harness.eval.judge import judge_answer, parse_covered
    from agent_harness.llm.fake import ScriptedModel
    from agent_harness.tools.registry import ToolRegistry

    q = Question("q1", "t", "b", "ref", nuggets=(frozenset(), frozenset(), frozenset()),
                 nugget_texts=("first point", "second point", "third point"))
    judge = ScriptedModel(['{"score": 2, "covered": [1, 3, 9], "reason": "misses one"}'])
    result = judge_answer(judge, q, "answer [doc:x]")
    assert result["covered"] == [1, 3] and result["nugget_recall"] == 0.6667  # out-of-range 9 ignored
    assert "1. first point" in judge.requests[0]["messages"][1]["content"]
    assert parse_covered('{"score": 1, "reason": "x"}', 3) is None
    assert judge_answer(judge, q, "")["nugget_recall"] == 0.0

    # R0 clips long questions instead of failing the search tool's 2,000-character limit
    long_question = "RecursiveCharacterTextSplitter chunk_overlap " + "details " * 600
    run = SingleShotRAG(ScriptedModel(["Use chunk_overlap [doc:lc/text_splitter.py_0_900]."]),
                        ToolRegistry(retrieval_tools)).run(long_question)
    assert run.status == "answered" and run.evidence_read == run.evidence_seen
