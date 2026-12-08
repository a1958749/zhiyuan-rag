"""JSONL run traces and deterministic replay.

Every run writes one file. Each line is an event: run_start, model_call, tool_call,
context, validation, run_end. Full tool results are stored even when the model only
saw a truncated preview, so any decision can be audited or replayed offline.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any


def message_digest(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


class TraceWriter:
    def __init__(self, directory: str | Path | None, run_id: str | None = None, observer=None):
        self.observer = observer  # optional callback(event) for live views (web UI); never affects the run
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.path = Path(directory) / f"{self.run_id}.jsonl" if directory else None
        self.events: list[dict] = []
        self._t0 = time.perf_counter()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, kind: str, **data: Any) -> dict:
        event = {"run_id": self.run_id, "seq": len(self.events), "kind": kind,
                 "t": round(time.perf_counter() - self._t0, 4), **data}
        self.events.append(event)
        if self.path:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        if self.observer:
            self.observer(event)
        return event


def load_trace(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def recorded_model_responses(events: list[dict]) -> list[dict]:
    return [e["response"] for e in events if e["kind"] == "model_call" and "response" in e]


def recorded_tool_results(events: list[dict]) -> list[dict]:
    return [e for e in events if e["kind"] == "tool_call" and e.get("executed")]


def summarize_trace(events: list[dict]) -> dict:
    """Compact human summary used by ``harness replay --summary``."""
    model_calls = [e for e in events if e["kind"] == "model_call"]
    tool_calls = [e for e in events if e["kind"] == "tool_call"]
    end = next((e for e in events if e["kind"] == "run_end"), {})
    return {
        "run_id": events[0]["run_id"] if events else None,
        "status": end.get("status"),
        "model_calls": len(model_calls),
        "tool_calls": [f"{e['name']}({json.dumps(e.get('arguments', {}), ensure_ascii=False)[:80]})"
                       for e in tool_calls],
        "latency_seconds": round(sum(e.get("response", {}).get("latency_seconds", 0) for e in model_calls), 2),
        "wait_seconds": round(sum(e.get("response", {}).get("wait_seconds", 0) for e in model_calls), 2),
        "answer": (end.get("answer") or "")[:400],
    }
