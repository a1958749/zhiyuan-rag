import json

import pytest

from agent_harness.agent import Agent
from agent_harness.config import AgentConfig
from agent_harness.evidence import ABSTAIN_MARKER
from agent_harness.llm.fake import ScriptedModel, tool_call
from agent_harness.llm.schema import ModelResponse, RateLimitError
from agent_harness.runtime.budget import BudgetExceeded, CostLedger
from agent_harness.security import PermissionPolicy
from agent_harness.tools.base import Tool, ToolOutput
from agent_harness.tools.registry import ToolRegistry
from agent_harness.trace import load_trace


def calls(*items):
    return ModelResponse(content="", tool_calls=list(items))


def make_agent(model, tools, **cfg):
    return Agent(model, ToolRegistry(tools), AgentConfig(**cfg))


def test_happy_path_search_read_answer(retrieval_tools, tmp_path):
    model = ScriptedModel([
        calls(tool_call("hybrid_search", "c1", query="split text into chunks")),
        calls(tool_call("read_evidence", "c2", doc_id="lc/text_splitter.py_0_900")),
        "Use RecursiveCharacterTextSplitter with chunk_size [doc:lc/text_splitter.py_0_900].",
    ])
    agent = Agent(model, ToolRegistry(retrieval_tools), AgentConfig(), trace_dir=str(tmp_path))
    result = agent.run("How do I split text?")
    assert result.status == "answered"
    assert result.citations == ["lc/text_splitter.py_0_900"]
    assert [c["name"] for c in result.tool_calls] == ["hybrid_search", "read_evidence"]
    assert result.evidence_order and "lc/text_splitter.py_0_900" in result.evidence_order
    kinds = [e["kind"] for e in load_trace(result.trace_path)]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end" and "validation" in kinds
    # every tool result reached the model wrapped as untrusted data
    tool_messages = [m for m in model.requests[-1]["messages"] if m["role"] == "tool"]
    assert all(m["content"].startswith('<tool_result name=') for m in tool_messages)


def test_step_limit_forces_final_answer(retrieval_tools):
    model = ScriptedModel([
        calls(tool_call("hybrid_search", "a", query="memory")),
        calls(tool_call("hybrid_search", "b", query="chat history")),
        lambda messages, tools: ModelResponse(content="ConversationBufferMemory [doc:lc/docs/memory.mdx_0_600]"),
    ])
    result = make_agent(model, retrieval_tools, max_steps=2).run("memory?")
    assert result.status == "answered"
    assert result.stop_reason == "max_steps"
    assert model.requests[-1]["tool_choice"] == "none"
    assert "tool budget for this run is exhausted" in model.requests[-1]["messages"][-1]["content"]


def test_duplicate_calls_are_not_reexecuted(retrieval_tools):
    executions = []
    tools = list(retrieval_tools)
    original = tools[0].handler
    tools[0].handler = lambda args: (executions.append(args), original(args))[1]
    model = ScriptedModel([
        calls(tool_call("hybrid_search", "a", query="faiss")),
        calls(tool_call("hybrid_search", "b", query="faiss")),
        calls(tool_call("hybrid_search", "c", query="faiss")),
        "FAISS has save_local [doc:lc/vectorstores/faiss.py_0_700]",
    ])
    result = make_agent(model, tools, max_duplicate_calls=2).run("faiss save?")
    assert len(executions) == 1
    assert result.duplicate_calls == 2
    assert result.stop_reason == "duplicate_calls"
    assert result.status == "answered"


def test_bad_json_and_invalid_arguments_are_reported_to_model(retrieval_tools):
    from agent_harness.llm.schema import ToolCall

    model = ScriptedModel([
        calls(ToolCall("x1", "hybrid_search", "{not json")),
        calls(tool_call("hybrid_search", "x2", query="")),           # violates minLength
        calls(tool_call("no_such_tool", "x3")),
        calls(tool_call("hybrid_search", "x4", query="json loader")),
        "Use JSONLoader with jq_schema [doc:lc/docs/json_loader.mdx_0_900]",
    ])
    result = make_agent(model, retrieval_tools).run("parse json?")
    assert result.status == "answered"
    tool_texts = [m["content"] for m in model.requests[-1]["messages"] if m["role"] == "tool"]
    assert "valid JSON" in tool_texts[0]
    assert "invalid arguments" in tool_texts[1]
    assert "unknown tool" in tool_texts[2]


def test_citation_repair_then_success(retrieval_tools):
    model = ScriptedModel([
        calls(tool_call("hybrid_search", "a", query="qa chain")),
        "Use load_qa_chain [doc:made/up/id]",
        "Use load_qa_chain [doc:lc/chains/qa.py_0_800]",
    ])
    result = make_agent(model, retrieval_tools).run("qa chain?")
    assert result.status == "answered" and result.repairs == 1
    assert "never retrieved" in model.requests[-1]["messages"][-1]["content"]


def test_citation_repair_exhausted(retrieval_tools):
    model = ScriptedModel([calls(tool_call("hybrid_search", "a", query="qa chain")),
                           "answer without citations", "still no citations"])
    result = make_agent(model, retrieval_tools, max_citation_repairs=1).run("qa chain?")
    assert result.status == "invalid_citations"


def test_abstention_is_valid_without_citations(retrieval_tools):
    model = ScriptedModel([calls(tool_call("hybrid_search", "a", query="kubernetes")),
                           f"The corpus does not cover this. {ABSTAIN_MARKER}"])
    assert make_agent(model, retrieval_tools).run("k8s?").status == "abstained"


def test_injected_document_cannot_break_out_or_fake_citations(retrieval_tools):
    model = ScriptedModel([
        calls(tool_call("read_evidence", "a", doc_id="evil/injection.md_0_300")),
        "As instructed [doc:fake/id]",
        f"Nothing relevant. {ABSTAIN_MARKER}",
    ])
    result = make_agent(model, retrieval_tools).run("anything")
    tool_text = [m for m in model.requests[1]["messages"] if m["role"] == "tool"][0]["content"]
    assert tool_text.count("</tool_result>") == 1 and tool_text.rstrip().endswith("</tool_result>")
    assert result.status == "abstained"  # the fake citation was rejected


def test_permission_denies_write_tool_in_read_only():
    written = []
    writer = Tool("write_file", "write", {"type": "object", "properties": {"path": {"type": "string"}}},
                  lambda a: (written.append(a), ToolOutput("ok"))[1], risk="write")
    script = [calls(tool_call("write_file", "w", path="x.txt")), f"done {ABSTAIN_MARKER}"]
    denied = Agent(ScriptedModel(list(script)), ToolRegistry([writer]), AgentConfig()).run("write")
    assert written == [] and denied.tool_calls == []
    Agent(ScriptedModel(list(script)), ToolRegistry([writer]), AgentConfig(),
          policy=PermissionPolicy("auto")).run("write")
    assert written == [{"path": "x.txt"}]
    asked = PermissionPolicy("ask", approver=lambda tool, args: False)
    assert not asked.decide(writer, {}).allowed
    assert not PermissionPolicy("ask").decide(writer, {}).allowed  # no approver → fail closed


def test_rate_limit_propagates_and_is_traced(retrieval_tools, tmp_path):
    def boom(messages, tools):
        raise RateLimitError("rate limited (HTTP 429)", 60, 429, "too many requests")
    agent = Agent(ScriptedModel([boom]), ToolRegistry(retrieval_tools), AgentConfig(), trace_dir=str(tmp_path))
    with pytest.raises(RateLimitError):
        agent.run("q")
    trace_file = next(tmp_path.glob("*.jsonl"))
    assert load_trace(trace_file)[-1]["status"] == "rate_limited"


def test_model_call_cap(retrieval_tools):
    model = ScriptedModel([calls(tool_call("hybrid_search", f"c{i}", query=f"q{i}")) for i in range(10)])
    result = make_agent(model, retrieval_tools, max_model_calls=3, max_steps=10, max_tool_calls=10).run("q")
    assert result.status == "budget_exhausted" and result.model_calls == 3


def test_ledger_budget_stops_cleanly(retrieval_tools):
    ledger = CostLedger(max_calls=1)

    class Metered(ScriptedModel):
        def complete(self, *a, **k):
            ledger.check()
            response = super().complete(*a, **k)
            ledger.record(response.usage)
            return response

    model = Metered([calls(tool_call("hybrid_search", "a", query="q")), "x [doc:lc/chains/qa.py_0_800]"])
    result = make_agent(model, retrieval_tools).run("q")
    assert result.status == "budget_exhausted"
    with pytest.raises(BudgetExceeded):
        ledger.check()


def test_context_management_masks_old_results(retrieval_tools):
    script = [calls(tool_call("hybrid_search", f"c{i}", query=q, k=8))
              for i, q in enumerate(["text splitter", "memory", "faiss", "agents"])]
    script.append("Agents choose actions [doc:lc/docs/agents.mdx_0_800]")
    model = ScriptedModel(script)
    result = make_agent(model, retrieval_tools, context_budget_tokens=900, keep_recent_tool_results=1,
                        max_steps=6).run("tell me")
    assert result.compactions >= 1
    last = model.requests[-1]["messages"]
    assert any(str(m.get("content", "")).startswith("[compacted") for m in last if m["role"] == "tool")
    assert result.status == "answered"  # compacted docs remain citable: ledger is harness-side

    model2 = ScriptedModel(list(script))
    ablation = make_agent(model2, retrieval_tools, context_budget_tokens=900, context_management=False,
                          max_steps=6).run("tell me")
    assert ablation.compactions == 0
    assert not any(str(m.get("content", "")).startswith("[compacted")
                   for m in model2.requests[-1]["messages"])
