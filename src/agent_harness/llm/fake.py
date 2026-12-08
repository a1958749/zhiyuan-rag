"""Deterministic models for tests and offline replay — no network, no cost."""

from __future__ import annotations

import json
from typing import Callable

from .schema import ModelError, ModelResponse, ToolCall, Usage


def tool_call(name: str, call_id: str | None = None, **arguments) -> ToolCall:
    return ToolCall(id=call_id or f"call_{name}", name=name, arguments_json=json.dumps(arguments))


class ScriptedModel:
    """Returns pre-scripted responses in order; records every request it receives.

    A script item may be a ModelResponse, a plain string (final answer) or a callable
    ``(messages, tools) -> ModelResponse`` for responses that depend on context.
    """

    def __init__(self, script: list[ModelResponse | str | Callable]):
        self.script = list(script)
        self.requests: list[dict] = []

    def complete(self, messages, tools=None, stage="agent", max_tokens=None, tool_choice=None,
                 on_text=None) -> ModelResponse:
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools, "stage": stage,
                              "tool_choice": tool_choice})
        if not self.script:
            raise ModelError("ScriptedModel exhausted")
        item = self.script.pop(0)
        if callable(item):
            item = item(messages, tools)
        if isinstance(item, str):
            item = ModelResponse(content=item)
        if item.usage == Usage():
            item.usage = Usage(sum(len(str(m.get("content", ""))) for m in messages) // 4, len(item.content) // 4 + 5)
        if on_text and item.content:
            for start in range(0, len(item.content), 16):  # emulate streamed deltas
                on_text(item.content[start:start + 16])
        return item


class ReplayModel:
    """Replays the model responses recorded in a trace, in order."""

    def __init__(self, responses: list[dict]):
        self.responses = list(responses)

    def complete(self, messages, tools=None, stage="agent", max_tokens=None, tool_choice=None,
                 on_text=None) -> ModelResponse:
        if not self.responses:
            raise ModelError("replay exhausted: the run diverged from the recorded trace")
        record = self.responses.pop(0)
        return ModelResponse(
            content=record.get("content", ""),
            tool_calls=[ToolCall(**call) for call in record.get("tool_calls", [])],
            usage=Usage(**record.get("usage", {})),
            finish_reason=record.get("finish_reason"),
            model=record.get("model"),
        )
