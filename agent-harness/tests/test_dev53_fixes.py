"""Fixes from the DEV53 failure analysis: judge format retry, judge failures as missing values,
rejudge, and the retrieve-before-answer guard."""

import json

from agent_harness.agent import Agent
from agent_harness.config import AgentConfig
from agent_harness.eval.dataset import Question
from agent_harness.eval.judge import judge_answer
from agent_harness.eval.rejudge import rejudge
from agent_harness.eval.report import build_report, render_markdown
from agent_harness.llm.fake import ScriptedModel, tool_call
from agent_harness.llm.schema import ModelResponse
from agent_harness.prompts import JUDGE_FORMAT_REMINDER, JUDGE_RETRY, RETRIEVE_FIRST
from agent_harness.tools.registry import ToolRegistry

Q = Question("q1", "t", "How to split?", "ref", nuggets=(frozenset(), frozenset()),
             nugget_texts=("first point", "second point"))
PROSE = "The error occurs because your schema names collide. Here's a concise summary: rename the field."


def test_judge_retries_once_when_it_answers_the_question_instead():
    judge = ScriptedModel([PROSE, '{"score": 2, "covered": [1], "reason": "misses one"}'])
    result = judge_answer(judge, Q, "Use RecursiveCharacterTextSplitter [doc:x]")
    assert result["score"] == 2 and result["nugget_recall"] == 0.5 and result["attempts"] == 2
    first, second = (r["messages"] for r in judge.requests)
    assert first[1]["content"].endswith(JUDGE_FORMAT_REMINDER)
    assert second[-2] == {"role": "assistant", "content": PROSE} and second[-1]["content"] == JUDGE_RETRY


def test_judge_gives_up_after_the_retry():
    judge = ScriptedModel([PROSE, PROSE])
    result = judge_answer(judge, Q, "answer [doc:x]")
    assert result["score"] is None and result["nugget_recall"] is None and result["attempts"] == 2
    assert len(judge.requests) == 2


def _record(condition, qid, score, recall, status="answered"):
    return {"condition": condition, "qid": qid, "status": status, "judge_score": score, "nugget_recall": recall,
            "tool_calls": [], "metrics": {}, "input_tokens": 0, "output_tokens": 0, "answer": "a [doc:x]"}


def test_report_treats_judge_failures_as_missing_not_zero():
    records = [_record("R0", "a", 3, 1.0), _record("A2", "a", None, None),   # A2 judge failed on a
               _record("R0", "b", 1, 0.0), _record("A2", "b", 3, 1.0),
               _record("R0", "c", 0, 0.0, "abstained"), _record("A2", "c", 0, 0.0, "abstained")]
    report = build_report(records)
    a2 = report["conditions"]["A2"]
    assert a2["means"]["judge"] == 1.5 and a2["means"]["nugget_recall"] == 0.5   # (3 + 0) / 2, not / 3
    assert a2["judge_unparsed"] == 1
    paired = report["paired"]["A2 - R0"]
    assert paired["nugget_recall"]["n"] == 2 and paired["nugget_recall"]["mean_delta"] == 0.5
    assert paired["model_calls"]["n"] == 3
    assert "judge failures" in render_markdown(report)


def test_report_survives_a_run_without_judge():
    report = build_report([_record("R0", "a", None, None), _record("A2", "a", None, None)])
    assert report["paired"]["A2 - R0"]["judge"]["n"] == 0


def test_rejudge_only_touches_failed_records(tmp_path):
    rows = [_record("R0", "q1", 3, 1.0), _record("A2", "q1", None, None)]
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    judge = ScriptedModel([PROSE, '{"score": 3, "covered": [1, 2], "reason": "ok"}'])
    summary = rejudge(tmp_path, {"q1": Q}, judge)
    assert summary["rejudged"] == 1 and summary["still_failed"] == 0 and summary["stopped"] is None
    after = [json.loads(l) for l in (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert after[0] == rows[0]
    assert after[1]["judge_score"] == 3 and after[1]["nugget_recall"] == 1.0 and after[1]["judge_attempts"] == 2
    assert len(list(tmp_path.glob("records.jsonl.bak-*"))) == 1


def _search():
    return ModelResponse(content="", tool_calls=[tool_call("hybrid_search", "c1", query="split text")])


CITED = "Use RecursiveCharacterTextSplitter [doc:lc/text_splitter.py_0_900]"


def test_answer_before_any_retrieval_is_sent_back_to_the_tools(retrieval_tools):
    model = ScriptedModel(["The bug is the duplicate name field; rename it.", _search(), CITED])
    result = Agent(model, ToolRegistry(retrieval_tools), AgentConfig()).run("split text?")
    assert result.status == "answered" and result.retrieve_nudges == 1 and result.repairs == 0
    assert model.requests[1]["messages"][-1] == {"role": "user", "content": RETRIEVE_FIRST}
    assert model.requests[1]["tool_choice"] is None   # tools stay available


def test_abstention_before_any_retrieval_is_also_sent_back(retrieval_tools):
    model = ScriptedModel(["Probably X. [INSUFFICIENT_EVIDENCE]", _search(), CITED])
    result = Agent(model, ToolRegistry(retrieval_tools), AgentConfig()).run("split text?")
    assert result.status == "answered" and result.retrieve_nudges == 1


def test_retrieve_guard_fires_only_once(retrieval_tools):
    model = ScriptedModel(["no evidence answer", "still no evidence", "x [INSUFFICIENT_EVIDENCE]"])
    result = Agent(model, ToolRegistry(retrieval_tools), AgentConfig()).run("q")
    assert result.retrieve_nudges == 1 and result.repairs == 1 and result.status == "abstained"


def test_retrieve_guard_skips_agents_without_retrieval_tools():
    model = ScriptedModel(["plain answer"])
    result = Agent(model, ToolRegistry([]), AgentConfig(require_citations=False)).run("q")
    assert result.status == "answered" and result.retrieve_nudges == 0


# ---------------------------------------------------------------- D0: DocsGPT's native ClassicRAG
def test_d0_reproduces_docsgpts_prompt_and_message_layout(retrieval_tools, tmp_path):
    from agent_harness.docsgpt_baseline import DocsGPTClassicRAG, source_label
    from agent_harness.llm.fake import ScriptedModel
    from agent_harness.tools.registry import ToolRegistry

    assert source_label("langchain/libs/community/vectorstores/faiss.py_37093_45867") == "faiss.py"
    model = ScriptedModel(["Use `save_local` and `load_local` [2]. Chunking is separate [1][2][9]."])
    d0 = DocsGPTClassicRAG(model, ToolRegistry(retrieval_tools), trace_dir=str(tmp_path), date="2026-12-08")
    result = d0.run("How do I save a FAISS index?")

    system, user = (m["content"] for m in model.requests[0]["messages"])
    assert system.startswith("You are DocsGPT") and "Today's date is 2026-12-08." in system
    assert "## Citations" in system and "## Boundaries" in system and "{%" not in system and "@@" not in system
    assert user.startswith('<documents>\n<document index="1">\n<source>')
    assert user.count("<document index=") == 6                       # ClassicRAG keeps chunks=6
    assert user.endswith("say so.\n\nHow do I save a FAISS index?")   # guard, blank line, then the question
    assert result.status == "answered" and result.model_calls == 1 and result.repairs == 0
    assert result.citations == [result.evidence_order[1], result.evidence_order[0]]   # [9] does not exist
    assert len(result.evidence_seen) == 6 and result.tool_calls == []


def test_d0_reports_an_empty_answer_instead_of_inventing_one(retrieval_tools, tmp_path):
    from agent_harness.docsgpt_baseline import DocsGPTClassicRAG
    from agent_harness.llm.fake import ScriptedModel
    from agent_harness.tools.registry import ToolRegistry

    result = DocsGPTClassicRAG(ScriptedModel(["   "]), ToolRegistry(retrieval_tools),
                               trace_dir=str(tmp_path)).run("anything")
    assert result.status == "no_answer" and result.citations == []
