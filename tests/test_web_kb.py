"""Web UI knowledge-base endpoints: upload -> background build -> activate, and their error paths."""

import base64
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from agent_harness.config import load_config
from agent_harness.llm.fake import ScriptedModel
from agent_harness.retrieval.embedder import HashEmbedder
from agent_harness.session import Session
from agent_harness.tools.registry import ToolRegistry
from agent_harness.web import server as web_server
from agent_harness.web.kb import DEFAULT_KB, KnowledgeBases
from agent_harness.web.server import WebApp, make_handler


@pytest.fixture
def kb_server(retrieval_tools, tmp_path):
    session = Session(load_config(None), model=ScriptedModel([]), retrieval=False, external=False)
    session.registry = ToolRegistry(retrieval_tools)
    switches = []
    session.use_index = lambda path, embedder, domain=None: switches.append((path, embedder, domain))
    kbs = KnowledgeBases("F:/corpus/index", root=tmp_path / "kb", embedder_kind="hash",
                         make=lambda kind, url: HashEmbedder(64))
    app = WebApp(session, trace_dir=str(tmp_path / "traces"), kbs=kbs)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield app, f"http://127.0.0.1:{httpd.server_address[1]}", switches
    httpd.shutdown()
    httpd.server_close()
    session.close()


def _post(url, payload):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(request, timeout=30).read())


def _error(url, payload) -> tuple[int, str]:
    with pytest.raises(urllib.error.HTTPError) as info:
        _post(url, payload)
    return info.value.code, json.loads(info.value.read())["error"]


def _file(name, text):
    return {"name": name, "data": base64.b64encode(text.encode()).decode()}


def test_upload_build_and_activate(kb_server):
    app, base, switches = kb_server
    listing = json.loads(urllib.request.urlopen(base + "/api/kb").read())
    assert listing["active"] == DEFAULT_KB and [b["name"] for b in listing["bases"]] == [DEFAULT_KB]

    started = _post(base + "/api/kb/upload", {"name": "team-docs", "files": [
        _file("runbook.md", "# Runbook\n\nRestart the ingest worker with `svc restart ingest`.\n"),
        _file("../../evil.py", "def rotate():\n    return 1\n")]})
    assert started["saved"] == ["runbook.md", "evil.py"] and started["state"] in ("building", "ready")
    for _ in range(100):
        status = json.loads(urllib.request.urlopen(base + "/api/kb/status?name=team-docs").read())
        if status["state"] != "building":
            break
        time.sleep(0.05)
    assert status["state"] == "ready" and status["files"] == 2

    listing = _post(base + "/api/kb/activate", {"name": "team-docs"})
    assert listing["active"] == "team-docs"
    path, embedder, domain = switches[-1]
    assert embedder == "hash" and domain == "team-docs" and "index-" in path
    info = json.loads(urllib.request.urlopen(base + "/api/info").read())
    assert info["kb"] == {"active": "team-docs", "label": "team-docs", "builtin": False, "enabled": True}
    assert [c["id"] for c in info["conditions"]] == ["A2", "A1", "R0"]

    _post(base + "/api/kb/activate", {"name": DEFAULT_KB})
    assert switches[-1] == ("F:/corpus/index", "http", None)


def test_upload_and_activate_errors(kb_server, monkeypatch):
    app, base, _ = kb_server
    assert _error(base + "/api/kb/upload", {"name": "bad name", "files": [_file("a.md", "x")]})[0] == 400
    code, message = _error(base + "/api/kb/upload", {"name": "ok", "files": [{"name": "a.md", "data": "%%%"}]})
    assert code == 400 and "invalid data" in message
    assert _error(base + "/api/kb/upload", {"name": "ok", "files": [_file("photo.png", "x")]})[0] == 400
    assert _error(base + "/api/kb/activate", {"name": "missing"})[0] == 404
    app._run_lock.acquire()
    try:
        assert _error(base + "/api/kb/activate", {"name": DEFAULT_KB})[0] == 409
    finally:
        app._run_lock.release()
    monkeypatch.setattr(web_server, "MAX_UPLOAD_BODY", 100)
    code, message = _error(base + "/api/kb/upload", {"name": "ok", "files": [_file("a.md", "x" * 500)]})
    assert code == 413 and "larger than" in message


def test_server_without_knowledge_bases_still_answers_info(retrieval_tools, tmp_path):
    session = Session(load_config(None), model=ScriptedModel([]), retrieval=False, external=False)
    session.registry = ToolRegistry(retrieval_tools)
    app = WebApp(session)
    assert app.kb_list() == {"active": DEFAULT_KB, "bases": [], "enabled": False}
    assert app.info()["kb"]["enabled"] is False
    session.close()
