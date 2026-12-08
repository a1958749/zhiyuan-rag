"""Switching a live session to a user knowledge base, domain-aware prompts, and the ingest CLI."""

import json

from agent_harness.agent import Agent
from agent_harness.cli import main
from agent_harness.config import load_config
from agent_harness.llm.fake import ScriptedModel, tool_call
from agent_harness.llm.schema import ModelResponse
from agent_harness.prompts import AGENT_SYSTEM, BASELINE_SYSTEM, DOMAIN_PHRASE, for_domain
from agent_harness.retrieval.embedder import HashEmbedder
from agent_harness.retrieval.ingest import ingest_folder
from agent_harness.session import Session


def test_for_domain_rewrites_only_the_domain_sentence():
    assert DOMAIN_PHRASE in AGENT_SYSTEM and DOMAIN_PHRASE in BASELINE_SYSTEM
    rewritten = for_domain(AGENT_SYSTEM, "team-docs")
    assert "LangChain" not in rewritten and "'team-docs' knowledge base" in rewritten
    assert for_domain(AGENT_SYSTEM, None) == AGENT_SYSTEM
    assert rewritten.count("[doc:<doc_id>]") == AGENT_SYSTEM.count("[doc:<doc_id>]")   # rules unchanged


def _kb(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    (source / "runbook.md").write_text("# Runbook\n\nRestart the ingest worker with `svc restart ingest`.\n",
                                       encoding="utf-8")
    out = tmp_path / "indexes" / "team"
    ingest_folder(source, out, HashEmbedder(64))
    return out


def test_session_switches_retrieval_to_a_user_knowledge_base(tmp_path):
    index = _kb(tmp_path)
    session = Session(load_config(None), model=ScriptedModel([]), retrieval=False, external=False)
    try:
        session.use_index(str(index), "hash", domain="team")
        assert session.domain == "team" and set(session.registry.names()) == {
            "hybrid_search", "dense_search", "exact_lookup", "read_evidence"}
        hits = session.registry.execute("hybrid_search", {"query": "restart ingest worker", "k": 3}).output
        doc_id = hits.data["results"][0]["doc_id"]
        assert doc_id.startswith("team/runbook.md_0_")

        model = ScriptedModel([ModelResponse("", [tool_call("read_evidence", "c1", doc_id=doc_id)]),
                               f"Run `svc restart ingest` [doc:{doc_id}]."])
        session.model = model
        result = session.runner("A2", trace_dir=str(tmp_path / "traces")).run("How do I restart ingest?")
        assert result.status == "answered" and result.citations == [doc_id]
        system = model.requests[0]["messages"][0]["content"]
        assert "'team' knowledge base" in system and "LangChain" not in system

        first = session._retrieval
        session.use_index(str(index), "hash", domain=None)   # switching again replaces the server
        assert session._retrieval is not first and session.domain is None
        assert session.sources.count(session._retrieval) == 1 and first not in session.sources
    finally:
        session.close()


def test_failed_switch_keeps_the_current_tools(tmp_path):
    session = Session(load_config(None), model=ScriptedModel([]), retrieval=False, external=False)
    before = session.registry
    try:
        try:
            session.use_index(str(tmp_path / "missing"), "hash", domain="x")
        except Exception:
            pass
        else:
            raise AssertionError("switching to a missing index must fail")
        assert session.registry is before and session.domain is None
    finally:
        session.close()


def test_ingest_cli_builds_an_index(tmp_path, capsys):
    source = tmp_path / "src"
    source.mkdir()
    (source / "notes.txt").write_text("rotate the signing keys every 90 days", encoding="utf-8")
    out = tmp_path / "indexes" / "notes"
    assert main(["ingest", str(source), "--out", str(out), "--embedder", "hash"]) == 0
    printed = capsys.readouterr().out
    assert '"chunks": 1' in printed and f"--index {out}" in printed
    assert "model_files_sha256" not in printed            # provenance stays in kb.json, not on screen
    assert json.loads((out / "kb.json").read_text(encoding="utf-8"))["file_list"] == ["notes.txt"]


def test_tool_and_ask_accept_an_ingested_index(tmp_path, capsys):
    index = _kb(tmp_path)
    assert main(["tool", "hybrid_search", '{"query": "restart ingest", "k": 2}', "--index", str(index)]) == 0
    assert '"doc_id": "team/runbook.md_0_' in capsys.readouterr().out

    from agent_harness.cli import _use_index
    config = load_config(None)
    assert _use_index(config, None) is None and config.retrieval.index_path != str(index)
    assert _use_index(config, str(index)) == "team"
    assert config.retrieval.index_path == str(index) and config.retrieval.embedder == "hash"
    try:
        _use_index(config, str(tmp_path))                 # a folder without kb.json
    except RuntimeError as exc:
        assert "harness ingest" in str(exc)
    else:
        raise AssertionError("a folder that is not a knowledge base must be refused")


def test_ask_prints_each_step_and_keeps_the_answer_separate(tmp_path):
    import io
    from agent_harness.cli import StepPrinter

    index = _kb(tmp_path)
    session = Session(load_config(None), model=ScriptedModel([]), retrieval=False, external=False)
    try:
        session.use_index(str(index), "hash", domain="team")
        doc_id = session.registry.execute("hybrid_search", {"query": "restart ingest", "k": 1}).output.data["results"][0]["doc_id"]
        session.model = ScriptedModel([
            ModelResponse("Let me look that up.", [tool_call("hybrid_search", "c1", query="restart ingest")]),
            ModelResponse("", [tool_call("read_evidence", "c2", doc_id=doc_id)]),
            f"Run `svc restart ingest` [doc:{doc_id}]."])
        out = io.StringIO()
        printer = StepPrinter(out)
        result = session.runner("A2", trace_dir=str(tmp_path / "t"), on_text=printer.on_text,
                                on_event=printer.on_event).run("How do I restart ingest?")
        printer.end_text()
    finally:
        session.close()
    text = out.getvalue()
    assert result.status == "answered"
    assert "Let me look that up.\n  [model #1] -> hybrid_search" in text        # thinking aloud ends its line
    assert '  hybrid_search {"query": "restart ingest"} -> 1 doc' in text and f"      {doc_id}" in text
    assert "  [model #2] -> read_evidence" in text and "  [model #3] -> answer" in text
    assert "  citation check: passed, 1 citations, all retrieved in this run" in text
    assert printer.last_text.strip() == result.answer.strip()               # only the last call is the answer
    assert all(line.isascii() for line in text.splitlines() if line.startswith("  "))   # step lines: ASCII only
