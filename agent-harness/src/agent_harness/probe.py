"""Endpoint probe: does it support tool calling, and how slow / rate-limited is it really?

Each round sends a request that should trigger a tool call, then (if it did) sends the tool
result back and expects a final answer. For every request we record client-side pacing
wait, network+inference latency, reported model name, and any rate-limit response.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import replace

from .config import ProviderConfig
from .llm.client import OpenAICompatClient
from .llm.schema import ModelError, RateLimitError
from .runtime.pacing import Pacer

PROBE_TOOL = {"type": "function", "function": {
    "name": "lookup_version",
    "description": "Return the latest released version of a Python package.",
    "parameters": {"type": "object", "properties": {"package": {"type": "string"}},
                   "required": ["package"], "additionalProperties": False}}}

PROBE_MESSAGES = [
    {"role": "system", "content": "You are a tool-using assistant. Use tools when they are relevant."},
    {"role": "user", "content": "What is the latest version of the package 'langchain'? Use the tool."},
]


def run_probe(provider: ProviderConfig, rounds: int = 2, interval: float | None = None,
              round_trip: bool = True, log=print) -> dict:
    config = replace(provider, retries=0)
    pacer = Pacer(interval if interval is not None else config.min_interval_seconds, None)
    client = OpenAICompatClient(config, pacer=pacer)
    requests = []

    def record(kind: str, fn):
        started = time.perf_counter()
        entry = {"kind": kind, "time": time.strftime("%H:%M:%S")}
        try:
            response = fn()
            entry.update(ok=True, wait=round(response.wait_seconds, 2), latency=round(response.latency_seconds, 2),
                         reported_model=response.model, tool_calls=[c.name for c in response.tool_calls],
                         content=(response.content or "")[:120], usage=[response.usage.input_tokens,
                                                                        response.usage.output_tokens])
            requests.append(entry)
            log(f"  {kind:<10} ok   wait={entry['wait']:>6.1f}s latency={entry['latency']:>6.2f}s "
                f"model={response.model} tool_calls={entry['tool_calls']}")
            return response
        except RateLimitError as exc:
            entry.update(ok=False, error="rate_limited", status=exc.status, body=exc.body[:300],
                         elapsed=round(time.perf_counter() - started, 2))
        except ModelError as exc:
            entry.update(ok=False, error=str(exc)[:300], elapsed=round(time.perf_counter() - started, 2))
        requests.append(entry)
        log(f"  {kind:<10} FAIL {entry['error']} {entry.get('body', '')[:160]}")
        return None

    try:
        for index in range(1, rounds + 1):
            log(f"round {index}/{rounds}")
            first = record("tool_turn", lambda: client.complete(PROBE_MESSAGES, tools=[PROBE_TOOL], stage="probe",
                                                                max_tokens=200))
            if first is None:
                if requests[-1].get("error") == "rate_limited":
                    break
                continue
            if round_trip and first.tool_calls:
                call = first.tool_calls[0]
                messages = PROBE_MESSAGES + [first.assistant_message(), {
                    "role": "tool", "tool_call_id": call.id, "content": json.dumps({"version": "0.3.27"})}]
                second = record("answer", lambda: client.complete(messages, tools=[PROBE_TOOL], stage="probe",
                                                                  max_tokens=200))
                if second is None and requests[-1].get("error") == "rate_limited":
                    break
    finally:
        client.close()

    ok = [r for r in requests if r.get("ok")]
    tool_turns = [r for r in requests if r["kind"] == "tool_turn" and r.get("ok")]
    return {
        "endpoint": config.base_url, "model": config.model, "interval_seconds": pacer.min_interval,
        "requests": requests,
        "summary": {
            "sent": len(requests), "ok": len(ok),
            "rate_limited": sum(1 for r in requests if r.get("error") == "rate_limited"),
            "tool_calling_supported": any(r["tool_calls"] for r in tool_turns) if tool_turns else None,
            "round_trip_ok": any(r["kind"] == "answer" and r.get("ok") and not r["tool_calls"] for r in requests),
            "latency_median": round(statistics.median([r["latency"] for r in ok]), 2) if ok else None,
            "latency_max": round(max(r["latency"] for r in ok), 2) if ok else None,
            "reported_models": sorted({str(r.get("reported_model")) for r in ok}),
        },
    }
