import sys

import pytest

from agent_harness.agent import Agent
from agent_harness.config import AgentConfig
from agent_harness.llm.fake import ScriptedModel, tool_call
from agent_harness.llm.schema import ModelResponse
from agent_harness.retrieval.search import rrf
from agent_harness.tools.registry import ToolRegistry


def test_rrf_fuses_and_breaks_ties_by_id():
    fused = rrf([["a", "b", "c"], ["b", "d"]], k=3)
    assert fused[0][0] == "b"
    assert [d for d, _ in fused] == ["b", "a", "d"]


def test_hybrid_search_returns_ranked_rows(searcher):
    result = searcher.hybrid_search("RecursiveCharacterTextSplitter chunk_size", k=3)
    ids = [r["doc_id"] for r in result["results"]]
    assert len(ids) == 3 and "lc/text_splitter.py_0_900" in ids
    assert all({"doc_id", "source", "score", "preview"} <= set(r) for r in result["results"])


def test_exact_lookup_is_case_sensitive_whole_token(searcher):
    rows = searcher.exact_lookup("load_qa_chain")["results"]
    assert [r["doc_id"] for r in rows] == ["lc/chains/qa.py_0_800"]
    assert searcher.exact_lookup("Load_qa_chain")["results"] == []
    assert searcher.exact_lookup("load_qa")["results"] == []  # not a whole token
    # ranking by mention count: the class file mentions it once, docs page once; both found
    assert len(searcher.exact_lookup("RecursiveCharacterTextSplitter")["results"]) == 2


def test_read_evidence_paginates(searcher):
    first = searcher.read_evidence("lc/docs/changelog.md_0_1200", max_chars=200)
    assert first["offset"] == 0 and first["next_offset"] == 200
    rest = searcher.read_evidence("lc/docs/changelog.md_0_1200", offset=200, max_chars=20000)
    assert rest["next_offset"] is None
    with pytest.raises(KeyError):
        searcher.read_evidence("nope")


@pytest.fixture
def mcp_source(tiny_index):
    from agent_harness.tools.mcp_client import MCPToolSource

    source = MCPToolSource(sys.executable, ["-m", "agent_harness.retrieval.server", "--index", str(tiny_index),
                                            "--embedder", "hash"], name="retrieval",
                           env={"PYTHONPATH": str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src")})
    source.start()
    yield source
    source.close()


def test_mcp_server_exposes_read_only_tools(mcp_source):
    tools = {t.name: t for t in mcp_source.tools()}
    assert set(tools) == {"hybrid_search", "dense_search", "exact_lookup", "read_evidence"}
    assert all(t.risk == "read" and t.source == "mcp:retrieval" for t in tools.values())
    assert tools["hybrid_search"].parameters["required"] == ["query"]
    output = tools["exact_lookup"].handler({"identifier": "JSONLoader"})
    assert not output.is_error
    assert output.data["results"][0]["doc_id"] == "lc/docs/json_loader.mdx_0_900"


def test_agent_end_to_end_over_mcp(mcp_source):
    model = ScriptedModel([
        ModelResponse(content="", tool_calls=[tool_call("exact_lookup", "c1", identifier="FAISS")]),
        ModelResponse(content="", tool_calls=[tool_call("read_evidence", "c2", doc_id="lc/vectorstores/faiss.py_0_700")]),
        "Call FAISS.save_local(folder_path) [doc:lc/vectorstores/faiss.py_0_700]",
    ])
    result = Agent(model, ToolRegistry(mcp_source.tools()), AgentConfig()).run("How to persist a FAISS index?")
    assert result.status == "answered"
    assert result.evidence_order[0] == "lc/vectorstores/faiss.py_0_700"


def test_unknown_doc_id_reaches_the_model_as_a_clear_tool_error(mcp_source):
    tools = {t.name: t for t in mcp_source.tools()}
    output = tools["read_evidence"].handler({"doc_id": "lc/text_splitter.py"})
    assert output.is_error
    assert "unknown doc_id 'lc/text_splitter.py'" in output.text and "exactly as a search returned it" in output.text
