"""Local web UI: one page, a few JSON endpoints, Server-Sent Events for live runs.

Standard library only (``http.server``), so the UI adds no dependencies. The page talks to:

    GET  /api/info              model, conditions, tools, session warnings, ledger totals
    POST /api/ask               {"question", "condition"} -> SSE stream: trace / text / done / error
    GET  /api/doc?id=&offset=   read_evidence through the retrieval MCP server (citation viewer)
    GET  /api/kb                knowledge bases (built-in corpus + your uploads) and the active one
    POST /api/kb/upload         {"name", "files": [{"name", "data": base64}]} -> saved, index built in background
    GET  /api/kb/status?name=   build progress
    POST /api/kb/activate       {"name"} -> switch the retrieval server to that knowledge base

Runs are serialized (one model conversation at a time); the server binds to 127.0.0.1 by default.
"""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import threading
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

from ..session import CONDITIONS
from .kb import DEFAULT_KB, KnowledgeBases, UploadError

STATIC = Path(__file__).parent / "static"
UI_CONDITIONS = ["A2", "A1", "R0"]
MAX_UPLOAD_BODY = 60 * 1024 * 1024   # base64 of the 40 MB upload limit, plus JSON overhead
PREVIEW_CHARS = 280


def _preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _tool_view(event: dict) -> dict:
    """Shrink a tool_call trace event to what the timeline needs (full results stay in the trace file)."""
    view = {k: event.get(k) for k in ("step", "name", "arguments", "outcome", "doc_ids", "duration_seconds",
                                       "truncated", "executed", "errors") if k in event}
    if "ranked" in event:  # R0: one search + packing
        view.update(arguments={"query": "(the question)"}, outcome="ok", doc_ids=event.get("packed", []),
                    ranked=event.get("ranked", []))
    full = event.get("result_full")
    data = None
    if isinstance(full, str):
        try:
            data = json.loads(full)
        except json.JSONDecodeError:
            pass
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        view["results"] = [{"doc_id": r.get("doc_id"), "source": r.get("source", ""),
                            "score": r.get("score"), "preview": _preview(r.get("preview") or r.get("text", ""), 160)}
                           for r in data["results"][:10]]
    elif isinstance(data, dict) and "doc_id" in data:
        view["document"] = {"doc_id": data.get("doc_id"), "source": data.get("source", ""),
                            "chars": len(data.get("text", "")), "preview": _preview(data.get("text", ""))}
    elif full is not None:
        view["text"] = _preview(full)
    elif event.get("shown") and not event.get("executed"):
        view["text"] = _preview(event["shown"])
    return view


def ui_event(event: dict) -> dict | None:
    """Map a trace event to a compact UI event; None = not shown."""
    kind = event["kind"]
    base = {"kind": kind, "t": event.get("t")}
    if kind == "run_start":
        return {**base, "agent": event.get("agent"), "tools": [t["function"]["name"] for t in event.get("tools", [])]}
    if kind == "model_call":
        response = event.get("response", {})
        return {**base, "stage": event.get("stage"), "latency": response.get("latency_seconds"),
                "wait": response.get("wait_seconds"), "usage": response.get("usage"),
                "tool_calls": [c["name"] for c in response.get("tool_calls", [])],
                "content_chars": len(response.get("content") or "")}
    if kind == "tool_call":
        return {**base, **_tool_view(event)}
    if kind == "context":
        return {**base, **{k: v for k, v in event.items() if k not in ("run_id", "seq", "kind", "t")}}
    if kind == "validation":
        return {**base, **{k: event.get(k) for k in ("ok", "reason", "cited", "unknown", "abstained", "attempt")}}
    if kind == "run_end":
        return {**base, "status": event.get("status"), "stop_reason": event.get("stop_reason")}
    return None


class WebApp:
    """Request logic, separate from HTTP so it can be tested with a fake session."""

    def __init__(self, session, trace_dir: str | None = None, kbs: KnowledgeBases | None = None):
        self.session = session
        self.trace_dir = trace_dir
        self.kbs = kbs
        self.active_kb = DEFAULT_KB
        self._run_lock = threading.Lock()   # one model run or one knowledge-base switch at a time

    def info(self) -> dict:
        config = self.session.config
        return {
            "model": config.provider.model,
            "base_url": config.provider.base_url,
            "conditions": [{"id": c, "label": CONDITIONS[c]} for c in UI_CONDITIONS],
            "tools": [{"name": t.name, "risk": t.risk, "description": t.description.splitlines()[0]}
                      for t in self.session.registry._tools.values() if t.name != "dense_search"],  # D0 only
            "warnings": list(self.session.warnings),
            "ledger": asdict(self.session.ledger.totals),
            "busy": self._run_lock.locked(),
            "kb": self._kb_view(),
        }

    # ------------------------------------------------------------------ knowledge bases
    def _kb_view(self) -> dict:
        if not self.kbs:
            return {"active": DEFAULT_KB, "label": "FreshStack LangChain", "builtin": True, "enabled": False}
        try:
            kb = self.kbs.get(self.active_kb)
            return {"active": kb.name, "label": kb.label, "builtin": kb.builtin, "enabled": True}
        except LookupError:
            return {"active": self.active_kb, "label": self.active_kb, "builtin": False, "enabled": True}

    def kb_list(self) -> dict:
        if not self.kbs:
            return {"active": DEFAULT_KB, "bases": [], "enabled": False}
        return {"active": self.active_kb, "enabled": True,
                "bases": [{"name": b.name, "label": b.label, "builtin": b.builtin, "files": b.files,
                           "chunks": b.chunks, **{"status": self.kbs.status(b.name)["state"]}}
                          for b in self.kbs.list()]}

    def kb_upload(self, name: str, files: list[dict]) -> dict:
        if not self.kbs:
            raise UploadError("knowledge bases are not enabled on this server")
        decoded = []
        for item in files or []:
            try:
                decoded.append((str(item.get("name", "")), base64.b64decode(item.get("data", ""), validate=True)))
            except (binascii.Error, ValueError, AttributeError):
                raise UploadError(f"file {item.get('name') if isinstance(item, dict) else item!r}: invalid data")
        saved = self.kbs.save_uploads(name, decoded)
        status = self.kbs.build(name)
        return {"name": name, "saved": saved, **status}

    def kb_status(self, name: str) -> dict:
        if not self.kbs:
            raise LookupError("knowledge bases are not enabled on this server")
        return {"name": name, **self.kbs.status(name)}

    def kb_activate(self, name: str) -> dict:
        if not self.kbs:
            raise LookupError("knowledge bases are not enabled on this server")
        kb = self.kbs.get(name)
        if not self._run_lock.acquire(blocking=False):
            raise BusyError("a question is still running")
        try:
            self.session.use_index(kb.index_path, kb.embedder, domain=None if kb.builtin else kb.name)
            self.active_kb = kb.name
            for other in self.kbs.list():   # old builds are safe to delete once nothing serves them
                if not other.builtin:
                    self.kbs.prune(other.name, in_use={kb.index_path})
        finally:
            self._run_lock.release()
        return self.kb_list()

    def ask(self, question: str, condition: str, emit: Callable[[str, dict], None]) -> dict | None:
        question = (question or "").strip()
        if not question:
            raise ValueError("question is empty")
        if condition not in UI_CONDITIONS:
            raise ValueError(f"unknown condition {condition!r}")
        if not self._run_lock.acquire(blocking=False):
            raise BusyError("another question is still running")
        try:
            def on_event(event: dict) -> None:
                view = ui_event(event)
                if view:
                    emit("trace", view)

            runner = self.session.runner(condition, trace_dir=self.trace_dir,
                                         on_text=lambda delta: emit("text", {"delta": delta}), on_event=on_event)
            result = runner.run(question)
            payload = result.to_dict()
            payload["condition"] = condition
            payload["sources"] = self._sources(result.citations)
            payload["ledger"] = asdict(self.session.ledger.totals)
            emit("done", payload)
            return payload
        finally:
            self._run_lock.release()

    def _sources(self, doc_ids: list[str]) -> dict:
        sources = {}
        for doc_id in doc_ids:
            out = self.session.registry.execute("read_evidence", {"doc_id": doc_id, "max_chars": 400}).output
            if not out.is_error and isinstance(out.data, dict):
                sources[doc_id] = {"source": out.data.get("source", ""), "preview": _preview(out.data.get("text", ""), 220)}
        return sources

    def doc(self, doc_id: str, offset: int = 0) -> dict:
        out = self.session.registry.execute("read_evidence", {"doc_id": doc_id, "offset": offset,
                                                              "max_chars": 12000}).output
        if out.is_error or not isinstance(out.data, dict):
            raise LookupError(out.text[:300])
        return out.data


class BusyError(RuntimeError):
    pass


def make_handler(app: WebApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "agent-harness"

        def log_message(self, fmt, *args):  # keep the console for run output
            pass

        # -------------------------------------------------------------- helpers
        def _json(self, status: int, data) -> None:
            body = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _static(self, name: str) -> None:
            path = (STATIC / name).resolve()
            if STATIC.resolve() not in path.parents or not path.is_file():
                return self._json(404, {"error": "not found"})
            body = path.read_bytes()
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript",):
                ctype += "; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        # -------------------------------------------------------------- routes
        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._static("index.html")
            if url.path.startswith("/static/"):
                return self._static(url.path[len("/static/"):])
            if url.path == "/api/info":
                return self._json(200, app.info())
            if url.path == "/api/kb":
                return self._json(200, app.kb_list())
            if url.path == "/api/kb/status":
                try:
                    return self._json(200, app.kb_status(parse_qs(url.query).get("name", [""])[0]))
                except LookupError as exc:
                    return self._json(404, {"error": str(exc)})
            if url.path == "/api/doc":
                query = parse_qs(url.query)
                try:
                    return self._json(200, app.doc(query.get("id", [""])[0], int(query.get("offset", ["0"])[0])))
                except (LookupError, ValueError) as exc:
                    return self._json(404, {"error": str(exc)})
            return self._json(404, {"error": "not found"})

        def _body(self, limit: int):
            length = int(self.headers.get("Content-Length", "0"))
            if length > limit:
                raise OverflowError(f"request body larger than {limit // (1024 * 1024)} MB")
            return json.loads(self.rfile.read(length) or b"{}")

        def do_POST(self):
            path = urlparse(self.path).path
            if path in ("/api/kb/upload", "/api/kb/activate"):
                return self._kb_post(path)
            if path != "/api/ask":
                return self._json(404, {"error": "not found"})
            try:
                body = self._body(1024 * 1024)
            except OverflowError as exc:
                self.close_connection = True
                return self._json(413, {"error": str(exc)})
            except (ValueError, json.JSONDecodeError):
                return self._json(400, {"error": "invalid JSON body"})
            question, condition = body.get("question", ""), body.get("condition", "A2")
            if not str(question).strip() or condition not in UI_CONDITIONS:
                return self._json(400, {"error": "question is empty or condition is unknown"})
            if app._run_lock.locked():
                return self._json(409, {"error": "another question is still running"})

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            connected = [True]

            def emit(event: str, data: dict) -> None:
                if not connected[0]:
                    return  # browser went away: finish the run quietly, the trace is still written
                try:
                    chunk = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    connected[0] = False

            try:
                app.ask(question, condition, emit)
            except BusyError as exc:
                emit("error", {"message": str(exc), "type": "busy"})
            except Exception as exc:  # rate limits, provider errors, config problems: show them in the page
                emit("error", {"message": str(exc), "type": type(exc).__name__})
            self.close_connection = True

        def _kb_post(self, path: str):
            try:
                body = self._body(MAX_UPLOAD_BODY)
            except OverflowError as exc:
                self.close_connection = True   # the unread body must not be parsed as the next request
                return self._json(413, {"error": str(exc)})
            except (ValueError, json.JSONDecodeError):
                return self._json(400, {"error": "invalid JSON body"})
            name = str(body.get("name", "")) if isinstance(body, dict) else ""
            try:
                if path == "/api/kb/upload":
                    return self._json(200, app.kb_upload(name, body.get("files") or []))
                return self._json(200, app.kb_activate(name))
            except UploadError as exc:
                return self._json(400, {"error": str(exc)})
            except LookupError as exc:
                return self._json(404, {"error": str(exc)})
            except BusyError as exc:
                return self._json(409, {"error": str(exc)})
            except Exception as exc:  # e.g. the retrieval server failed to start on the new index
                return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def serve(session, host: str = "127.0.0.1", port: int = 8765, trace_dir: str | None = None,
          ready: Callable[[str], None] | None = None, kb_root: str | None = "kb") -> None:
    retrieval = session.config.retrieval
    kbs = KnowledgeBases(retrieval.index_path, root=kb_root, embedder_url=retrieval.embedder_url,
                         default_embedder=retrieval.embedder) if kb_root else None
    app = WebApp(session, trace_dir, kbs)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    url = f"http://{host}:{port}"
    if ready:
        ready(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
