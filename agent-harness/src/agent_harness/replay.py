"""Deterministic offline replay of a recorded agent run (no network, no cost)."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import fields

from .agent import Agent
from .config import AgentConfig
from .llm.fake import ReplayModel
from .tools.base import Tool, ToolOutput
from .tools.registry import ToolRegistry
from .trace import load_trace, recorded_model_responses, recorded_tool_results


def replay_trace(path: str) -> dict:
    events = load_trace(path)
    start = next(e for e in events if e["kind"] == "run_start")
    end = next((e for e in events if e["kind"] == "run_end"), {})
    if start.get("agent") == "R0":
        raise ValueError("replay supports agent runs; R0 baseline traces are single-shot")
    queues: dict[str, deque] = defaultdict(deque)
    for event in recorded_tool_results(events):
        queues[event["name"]].append(event)

    def make_handler(name: str):
        def handler(_args: dict) -> ToolOutput:
            if not queues[name]:
                raise RuntimeError(f"replay diverged: no recorded result left for {name}")
            event = queues[name].popleft()
            import json
            try:
                data = json.loads(event.get("result_full", ""))
            except (TypeError, ValueError):
                data = None
            return ToolOutput(event.get("result_full", ""), data=data, is_error=event.get("outcome") == "error")
        return handler

    tools = [Tool(spec["function"]["name"], spec["function"].get("description", ""),
                  spec["function"]["parameters"], make_handler(spec["function"]["name"]))
             for spec in start.get("tools", [])]
    known = {f.name for f in fields(AgentConfig)}
    config = AgentConfig(**{k: v for k, v in start.get("config", {}).items() if k in known})
    agent = Agent(ReplayModel(recorded_model_responses(events)), ToolRegistry(tools), config,
                  trace_dir=None, name=f"replay:{start.get('agent')}")
    result = agent.run(start["question"])
    original_tools = [e["name"] for e in recorded_tool_results(events)]
    replayed_tools = [c["name"] for c in result.tool_calls]
    return {
        "matched": result.answer == end.get("answer") and result.status == end.get("status")
                   and replayed_tools == original_tools,
        "original_status": end.get("status"), "replayed_status": result.status,
        "original_tools": original_tools, "replayed_tools": replayed_tools,
    }
