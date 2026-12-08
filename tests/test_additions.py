import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from agent_harness.agent import Agent
from agent_harness.config import AgentConfig, MCPServerConfig, ProviderConfig, load_config
from agent_harness.llm.client import OpenAICompatClient, parse_stream
from agent_harness.llm.fake import ScriptedModel, tool_call
from agent_harness.llm.schema import ModelResponse, RateLimitError
from agent_harness.runtime.pacing import Pacer
from agent_harness.session import Session
from agent_harness.tools.registry import ToolRegistry

SRC = str(Path(__file__).resolve().parents[1] / "src")


# --- streaming -------------------------------------------------------------------------
def sse(*chunks) -> str:
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


STREAM = sse(
    {"model": "m-r", "choices": [{"delta": {"content": "Hel"}}]},
    {"choices": [{"delta": {"content": "lo"}}]},
    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "hybrid_", "arguments": "{\"qu"}}]}}]},
    {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "search", "arguments": "ery\": \"x\"}"}}]}}]},
    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}},
)


def test_parse_stream_assembles_text_tool_calls_and_usage():
    seen = []
    response = parse_stream(STREAM.splitlines(), seen.append)
    assert seen == ["Hel", "lo"] and response.content == "Hello"
    assert response.tool_calls[0].name == "hybrid_search"
    assert response.tool_calls[0].parse_arguments() == {"query": "x"}
    assert (response.usage.input_tokens, response.usage.output_tokens) == (9, 4)
    assert response.finish_reason == "tool_calls" and response.model == "m-r"


def test_client_streams_over_http(monkeypatch):
    monkeypatch.setenv("HARNESS_API_KEY", "k")
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, text=STREAM, headers={"content-type": "text/event-stream"})

    client = OpenAICompatClient(ProviderConfig(base_url="https://e.test/v1"), transport=httpx.MockTransport(handler))
    deltas = []
    response = client.complete([{"role": "user", "content": "hi"}], on_text=deltas.append)
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert "".join(deltas) == "Hello" and response.tool_calls[0].name == "hybrid_search"


def test_streaming_request_still_detects_rate_limit(monkeypatch):
    monkeypatch.setenv("HARNESS_API_KEY", "k")
    client = OpenAICompatClient(ProviderConfig(base_url="https://e.test/v1"),
                                transport=httpx.MockTransport(lambda r: httpx.Response(429, text="slow")))
    with pytest.raises(RateLimitError):
        client.complete([{"role": "user", "content": "hi"}], on_text=lambda t: None)


def test_agent_forwards_stream_callback(retrieval_tools):
    deltas = []
    model = ScriptedModel([ModelResponse("", [tool_call("hybrid_search", "a", query="memory")]),
                           "ConversationBufferMemory [doc:lc/docs/memory.mdx_0_600]"])
    Agent(model, ToolRegistry(retrieval_tools), AgentConfig(), on_text=deltas.append).run("q")
    assert "".join(deltas) == "ConversationBufferMemory [doc:lc/docs/memory.mdx_0_600]"


# --- pacing across threads/processes ----------------------------------------------------
def test_shared_pacer_serialises_concurrent_callers(tmp_path):
    state = tmp_path / "pace.json"
    starts = []

    def worker():
        Pacer(0.3, state).wait_turn()
        starts.append(time.monotonic())

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    starts.sort()
    assert all(b - a >= 0.25 for a, b in zip(starts, starts[1:])), starts
    assert not state.with_suffix(".json.lock").exists()


# --- context: LLM summarisation strategy ------------------------------------------------
def test_summarize_compaction_calls_model_once_per_result(retrieval_tools):
    script = [ModelResponse("", [tool_call("hybrid_search", f"c{i}", query=q, k=8)])
              for i, q in enumerate(["text splitter", "memory", "faiss"])]

    def respond(messages, tools):
        if messages[0]["content"].startswith("Summarize this tool result"):
            return ModelResponse("Search results about splitters and memory.")
        return script.pop(0) if script else ModelResponse("FAISS [doc:lc/vectorstores/faiss.py_0_700]")

    model = ScriptedModel([respond] * 12)
    result = Agent(model, ToolRegistry(retrieval_tools), AgentConfig(
        context_budget_tokens=900, keep_recent_tool_results=1, compaction="summarize")).run("q")
    summaries = [r for r in model.requests if r["stage"] == "compaction"]
    assert result.status == "answered" and summaries
    assert len(summaries) == len({id(r) for r in summaries})
    final = model.requests[-1]["messages"]
    assert any(str(m.get("content", "")).startswith("[compacted summary]") for m in final if m["role"] == "tool")


# --- general mode: external MCP servers + workspace tools + permissions -----------------
def _external(tiny_index, name="docs", **kw):
    return MCPServerConfig(name=name, command=sys.executable, env={"PYTHONPATH": SRC}, args=[
        "-m", "agent_harness.retrieval.server", "--index", str(tiny_index), "--embedder", "hash"], **kw)


def test_general_mode_uses_external_mcp_and_workspace(tiny_index, tmp_path):
    (tmp_path / "notes.md").write_text("Deploy with uvicorn app:main --port 9000\n", encoding="utf-8")
    config = load_config(None)
    config.workspace = str(tmp_path)
    config.mcp_servers = [_external(tiny_index), _external(tiny_index, name="mirror", prefix_tools=True),
                          MCPServerConfig(name="broken", command=sys.executable, args=["-c", "raise SystemExit(3)"],
                                          start_timeout=20)]
    model = ScriptedModel([
        ModelResponse("", [tool_call("grep", "g", pattern="uvicorn")]),
        ModelResponse("", [tool_call("exact_lookup", "e", identifier="FAISS")]),
        ModelResponse("", [tool_call("write_file", "w", path="out.txt", content="x")]),
        "Run uvicorn app:main --port 9000 [doc:file:notes.md]; FAISS docs [doc:lc/vectorstores/faiss.py_0_700]",
    ])
    with Session(config, model=model, retrieval=False) as session:
        names = {t.name for t in session.external_tools}
        assert {"hybrid_search", "exact_lookup", "read_evidence"} <= names
        assert "mirror__hybrid_search" in names
        assert any("broken" in w for w in session.warnings)
        result = session.runner("general").run("How do I deploy, and where are FAISS docs?")
    assert result.status == "answered"
    assert set(result.citations) == {"file:notes.md", "lc/vectorstores/faiss.py_0_700"}
    assert not (tmp_path / "out.txt").exists()
    # read-only sessions do not even offer write tools (least privilege)
    assert "write_file" not in [t["function"]["name"] for t in model.requests[0]["tools"]]


def test_ask_mode_without_approver_denies_writes(tmp_path):
    config = load_config(None, {"agent.permission_mode": "ask"})
    config.workspace = str(tmp_path)
    model = ScriptedModel([ModelResponse("", [tool_call("write_file", "w", path="out.txt", content="x")]),
                           "Could not write. [INSUFFICIENT_EVIDENCE]"])
    with Session(config, model=model, retrieval=False, interactive=False) as session:
        result = session.runner("general").run("write a file")
    assert not (tmp_path / "out.txt").exists() and result.status == "abstained"
    denied = [m["content"] for m in model.requests[-1]["messages"] if m["role"] == "tool"][-1]
    assert "Permission denied" in denied and "no approver" in denied


def test_prompt_override_from_file(tmp_path, retrieval_tools):
    prompt = tmp_path / "agent.txt"
    prompt.write_text("CUSTOM PROMPT", encoding="utf-8")
    config = load_config(None, {"prompts.agent": str(prompt)})
    model = ScriptedModel(["x [INSUFFICIENT_EVIDENCE]"])
    with Session(config, model=model, retrieval=False) as session:
        session.registry = ToolRegistry(retrieval_tools)
        session.runner("A2").run("q")
    assert model.requests[0]["messages"][0]["content"] == "CUSTOM PROMPT"


def test_unknown_config_keys_fail_loudly():
    with pytest.raises(ValueError):
        load_config(None, {"agent.max_stepz": 3})


# --- CLI ---------------------------------------------------------------------------------
def test_cli_tool_commands(tiny_index, tmp_path):
    config = tmp_path / "cfg.json"
    config.write_text(json.dumps({"retrieval": {"index_path": str(tiny_index), "embedder": "hash"}}),
                      encoding="utf-8")
    env = {**__import__("os").environ, "PYTHONPATH": SRC, "HARNESS_API_KEY": "unused"}
    run = lambda *a: subprocess.run([sys.executable, "-m", "agent_harness", "-c", str(config), *a],
                                    capture_output=True, text=True, encoding="utf-8", env=env, timeout=120)
    listed = run("tool", "list")
    assert listed.returncode == 0 and "exact_lookup" in listed.stdout and "[read]" in listed.stdout
    found = run("tool", "exact_lookup", json.dumps({"identifier": "load_qa_chain"}))
    assert found.returncode == 0 and "lc/chains/qa.py_0_800" in found.stdout


def test_reasoning_usage_cost_and_truncation(retrieval_tools):
    from agent_harness.agent import Agent
    from agent_harness.eval.judge import parse_judgement
    from agent_harness.llm.client import parse_response
    from agent_harness.runtime.budget import CostLedger

    body = {"model": "m", "choices": [{"message": {"content": "", "reasoning_content": "thinking..."},
                                       "finish_reason": "length"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2048, "credit": 0.14,
                      "completion_tokens_details": {"reasoning_tokens": 2048}}}
    response = parse_response(body)
    assert (response.usage.reasoning_tokens, response.usage.cost) == (2048, 0.14)
    ledger = CostLedger()
    ledger.record(response.usage)
    ledger.record(response.usage)
    assert ledger.totals.cost == 0.28  # no configured prices -> provider-reported cost

    model = ScriptedModel([ModelResponse("", [], finish_reason="length")])
    result = Agent(model, ToolRegistry(retrieval_tools)).run("q")
    assert result.status == "truncated" and result.repairs == 0  # not mislabelled as invalid citations

    cut = '{"score": 3, "reason": "The candidate correctly explains that HNSWLib stores vec'
    assert parse_judgement(cut)["score"] == 3
