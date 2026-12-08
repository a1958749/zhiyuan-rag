"""harness ingest: chunking, ids, skipping, and an end-to-end build that the searcher can query."""

import json

import pytest

from agent_harness.evidence import CITATION
from agent_harness.retrieval.embedder import HashEmbedder
from agent_harness.retrieval.ingest import chunk_text, collect_documents, ingest_folder
from agent_harness.retrieval.index import CorpusIndex
from agent_harness.retrieval.search import Searcher


def test_chunks_cover_text_with_overlap_and_prefer_paragraph_breaks():
    text = ("para one " * 40).strip() + "\n\n" + ("para two " * 40).strip() + "\n\n" + ("tail " * 30)
    spans = chunk_text(text, chunk_chars=500, overlap=50)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(b > a for a, b in spans)
    assert all(spans[i + 1][0] < spans[i][1] for i in range(len(spans) - 1))   # overlapping, no gaps
    assert text[spans[0][1] - 2: spans[0][1]] == "\n\n"                          # cut at the blank line
    with pytest.raises(ValueError):
        chunk_text("x", chunk_chars=100, overlap=100)


def _folder(tmp_path):
    root = tmp_path / "docs"
    (root / "guide").mkdir(parents=True)
    (root / "guide" / "setup notes.md").write_text("# Setup\n\nRun `widgetctl init --force` to reset the cache.\n",
                                                   encoding="utf-8")
    (root / "api.py").write_text("def frobnicate(level: int) -> str:\n    '''Return the frobnication.'''\n",
                                 encoding="utf-8")
    (root / "page.html").write_text("<html><script>evil()</script><p>Tokens expire after 30 minutes.</p></html>",
                                    encoding="utf-8")
    (root / ".secrets.json").write_text('{"key": "do-not-index"}', encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config.txt").write_text("hidden", encoding="utf-8")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "lib.js").write_text("ignored()", encoding="utf-8")
    (root / "image.png").write_bytes(b"\x89PNG")
    (root / "empty.txt").write_text("   ", encoding="utf-8")
    return root


def test_collect_skips_hidden_tool_and_binary_files_and_makes_citable_ids(tmp_path):
    skipped = []
    docs, files = collect_documents(_folder(tmp_path), "mykb", on_skip=lambda f, why: skipped.append((f, why)))
    assert files == ["api.py", "guide/setup notes.md", "page.html"]
    assert skipped == [("empty.txt", "no text")]
    ids = [d["doc_id"] for d in docs]
    assert any(i.startswith("mykb/guide/setup_notes.md_0_") for i in ids)   # space in the file name -> "_"
    for doc_id in ids:   # every id survives the citation regex intact
        assert CITATION.fullmatch(f"[doc:{doc_id}]").group(1) == doc_id
    html_doc = next(d for d in docs if d["metadata"]["source"] == "page.html")
    assert "Tokens expire" in html_doc["text"] and "evil" not in html_doc["text"]
    assert all("do-not-index" not in d["text"] for d in docs)


def test_ingest_builds_an_index_the_searcher_can_use(tmp_path):
    out = tmp_path / "indexes" / "mykb"
    summary = ingest_folder(_folder(tmp_path), out, HashEmbedder(64))
    assert summary["name"] == "mykb" and summary["files"] == 3 and summary["chunks"] >= 3
    assert json.loads((out / "kb.json").read_text(encoding="utf-8"))["file_list"][0] == "api.py"
    searcher = Searcher(CorpusIndex.load(out), HashEmbedder(64))
    top = searcher.exact_lookup("frobnicate", 3)["results"][0]
    assert top["doc_id"].startswith("mykb/api.py_0_") and top["source"] == "api.py"
    hits = searcher.hybrid_search("widgetctl init reset cache", 3)["results"]
    assert hits[0]["source"] == "guide/setup notes.md"
    assert "widgetctl" in searcher.read_evidence(hits[0]["doc_id"])["text"]


def test_ingest_refuses_foreign_folders_and_bad_names(tmp_path):
    foreign = tmp_path / "not_a_kb"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("x", encoding="utf-8")
    source = _folder(tmp_path)
    with pytest.raises(ValueError, match="not a knowledge base"):
        ingest_folder(source, foreign, HashEmbedder(64))
    with pytest.raises(ValueError, match="name"):
        ingest_folder(source, tmp_path / "ok", HashEmbedder(64), name="bad name!")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no readable files"):
        ingest_folder(empty, tmp_path / "out2", HashEmbedder(64))
