"""Provider-neutral message and response types (OpenAI Chat Completions shaped)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments_json: str  # raw string from the model; may be malformed

    def parse_arguments(self) -> dict:
        """Parse arguments; raise ValueError with a model-readable message on failure."""
        text = self.arguments_json.strip() or "{}"
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"arguments are not valid JSON: {exc.msg} at position {exc.pos}") from exc
        if not isinstance(value, dict):
            raise ValueError("arguments must be a JSON object")
        return value

    def to_message_part(self) -> dict:
        return {"id": self.id, "type": "function",
                "function": {"name": self.name, "arguments": self.arguments_json}}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0          # includes reasoning tokens on reasoning models
    reasoning_tokens: int = 0
    cost: float = 0.0               # provider-reported charge for the call (e.g. a gateway's "credit"), 0 if absent

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens,
                     self.reasoning_tokens + other.reasoning_tokens, round(self.cost + other.cost, 6))

    @classmethod
    def from_api(cls, usage: dict | None) -> "Usage":
        usage = usage or {}
        details = usage.get("completion_tokens_details") or {}
        reasoning = details.get("reasoning_tokens") or usage.get("completion_thinking_tokens") or 0
        cost = usage.get("credit") or usage.get("cost") or 0
        return cls(int(usage.get("prompt_tokens", 0) or 0), int(usage.get("completion_tokens", 0) or 0),
                   int(reasoning or 0), float(cost) if isinstance(cost, (int, float)) else 0.0)


@dataclass
class ModelResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None
    model: str | None = None          # model name reported by the endpoint
    latency_seconds: float = 0.0       # network + inference time of the successful attempt
    wait_seconds: float = 0.0          # time spent in client-side pacing before sending
    attempts: int = 1
    raw: dict[str, Any] | None = None

    def assistant_message(self) -> dict:
        message: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [call.to_message_part() for call in self.tool_calls]
        return message


class ModelError(RuntimeError):
    """Non-retryable provider failure."""


class RateLimitError(ModelError):
    """The endpoint refused the request because of rate limiting."""

    def __init__(self, message: str, cooldown_seconds: float, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.cooldown_seconds = cooldown_seconds
        self.status = status
        self.body = body
