"""Web UI server: SSE run stream, citation sources, evidence reader, busy lock, static files."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from agent_harness.config import load_config
from agent_harness.llm.fake import ScriptedModel, tool_call
from agent_harness.llm.schema import ModelResponse
from agent_harness.session import Session
from agent_harness.tools.registry import ToolRegistry
from agent_harness.web.server import WebApp, make_handler, ui_event

FAISS = "lc/vectorstores/faiss.py_0_700"


def _session(script, retrieval_tools, tmp_path):
    config = load_config(None)
    config.trace_dir = str(tmp_path / "traces")
    session = Session(config, model=ScriptedModel(script), retrieval=False, external=False)
    session.registry = ToolRegistry(retrieval_tools)
    return session


@pytest.fixture
def server(retrieval_tools, tmp_path):
    session = _session([
        ModelResponse("Let me look.", [tool_call("exact_lookup", "c1", identifier="FAISS")]),
        f"Use `save_local` and `load_local` [doc:{FAISS}].",
    ], retrieval_tools, tmp_path)
    app = WebApp(session, trace_dir=str(tmp_path / "traces"))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield app, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()
    session.close()


def _sse(body: bytes) -> list[tuple[str, dict]]:
    events = []
    for block in body.decode("utf-8").split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines:
            events.append((lines["event"], json.loads(lines["data"])))
    return events


def _post(url, payload):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=30)


def test_ask_streams_trace_text_and_done(server):
    app, base = server
    with _post(base + "/api/ask", {"question": "How do I save FAISS?", "condition": "A2"}) as response:
        assert response.headers["Content-Type"].startswith("text/event-stream")
        events = _sse(response.read())
    kinds = [e for e, _ in events]
    assert kinds[-1] == "done" and "text" in kinds and "error" not in kinds
    traces = [d for e, d in events if e == "trace"]
    assert [t["kind"] for t in traces][:3] == ["run_start", "model_call", "tool_call"]
    tool = next(t for t in traces if t["kind"] == "tool_call")
    assert tool["name"] == "exact_lookup" and FAISS in tool["doc_ids"] and tool["results"][0]["doc_id"]
    assert "result_full" not in tool  # full results stay in the trace file, not the page
    done = events[-1][1]
    assert done["status"] == "answered" and done["citations"] == [FAISS]
    assert done["sources"][FAISS]["source"] == "https://x/faiss.py"
    assert done["condition"] == "A2" and done["ledger"]["model_calls"] >= 0


def test_info_doc_and_static(server):
    _, base = server
    info = json.loads(urllib.request.urlopen(base + "/api/info").read())
    assert [c["id"] for c in info["conditions"]] == ["A2", "A1", "R0"]
    assert {t["name"] for t in info["tools"]} == {"hybrid_search", "exact_lookup", "read_evidence"}
    doc = json.loads(urllib.request.urlopen(base + f"/api/doc?id={FAISS}").read())
    assert "save_local" in doc["text"] and doc["next_offset"] is None
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(base + "/api/doc?id=nope")
    assert err.value.code == 404
    page = urllib.request.urlopen(base + "/").read().decode("utf-8")
    assert "/static/app.js" in page
    for name in ("app.js", "style.css"):
        assert urllib.request.urlopen(base + "/static/" + name).status == 200
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(base + "/static/../server.py")
    assert err.value.code == 404


def test_bad_requests_and_busy_lock(server):
    app, base = server
    for payload in ({"question": " ", "condition": "A2"}, {"question": "q", "condition": "general"}):
        with pytest.raises(urllib.error.HTTPError) as err:
            _post(base + "/api/ask", payload)
        assert err.value.code == 400  # "general" (write tools) is not reachable from the page
    app._run_lock.acquire()
    try:
        with pytest.raises(urllib.error.HTTPError) as err:
            _post(base + "/api/ask", {"question": "q", "condition": "A2"})
        assert err.value.code == 409
    finally:
        app._run_lock.release()


def test_provider_error_is_reported_in_stream(retrieval_tools, tmp_path):
    class Exploding:
        def complete(self, *a, **k):
            raise RuntimeError("HARNESS_API_KEY contains non-ASCII characters")

    session = _session([], retrieval_tools, tmp_path)
    session.model = Exploding()
    events = []
    with pytest.raises(RuntimeError):
        WebApp(session).ask("q", "A2", lambda e, d: events.append((e, d)))
    assert not WebApp(session)._run_lock.locked()


def test_r0_events_map_to_timeline(retrieval_tools, tmp_path):
    session = _session([f"Chunk size is set on the splitter [doc:lc/text_splitter.py_0_900]."], retrieval_tools,
                       tmp_path)
    events = []
    result = WebApp(session).ask("chunk_size RecursiveCharacterTextSplitter", "R0", lambda e, d: events.append((e, d)))
    tool = next(d for e, d in events if e == "trace" and d["kind"] == "tool_call")
    assert tool["name"] == "hybrid_search+pack" and tool["doc_ids"] and tool["ranked"]
    assert result["status"] == "answered" and any(e == "text" for e, _ in events)


def test_ui_event_drops_unknown_kinds():
    assert ui_event({"kind": "something_else"}) is None
