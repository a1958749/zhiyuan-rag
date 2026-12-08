"""OpenAI-compatible Chat Completions client with tool calling, pacing and honest timing."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Iterable, Protocol

import httpx

from ..config import ProviderConfig
from ..runtime.budget import CostLedger
from ..runtime.pacing import Pacer
from .schema import ModelError, ModelResponse, RateLimitError, ToolCall, Usage

_RATE_LIMIT_MARKERS = ("rate_limit", "rate limit", "too many requests", "1007", "请求过于频繁", "限流")


class ChatModel(Protocol):
    """Anything that turns messages (+ optional tool schemas) into a ModelResponse."""

    def complete(self, messages: list[dict], tools: list[dict] | None = None,
                 stage: str = "agent", max_tokens: int | None = None,
                 tool_choice: str | None = None,
                 on_text: Callable[[str], None] | None = None) -> ModelResponse: ...


def _is_rate_limited(status: int, body: str) -> bool:
    if status == 429:
        return True
    lowered = body.lower()
    return status in (403, 503) and any(marker in lowered for marker in _RATE_LIMIT_MARKERS)


def _retry_after(headers: httpx.Headers) -> float | None:
    value = headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def parse_response(body: dict) -> ModelResponse:
    """Parse an OpenAI-style chat completion body into a ModelResponse."""
    try:
        choice = body["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ModelError(f"malformed completion body: {str(body)[:300]}") from exc
    calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function") or {}
        arguments = function.get("arguments", "")
        if not isinstance(arguments, str):  # some gateways return parsed objects
            arguments = json.dumps(arguments, ensure_ascii=False)
        calls.append(ToolCall(id=call.get("id") or f"call_{index}", name=function.get("name", ""),
                              arguments_json=arguments))
    usage = body.get("usage") or {}
    return ModelResponse(
        content=message.get("content") or "",
        tool_calls=calls,
        usage=Usage.from_api(usage),
        finish_reason=choice.get("finish_reason"),
        model=body.get("model"),
        raw=body,
    )


def parse_stream(lines: Iterable[str], on_text: Callable[[str], None], emitted: list | None = None) -> ModelResponse:
    """Assemble an OpenAI-style SSE stream: text deltas, indexed tool-call fragments, usage."""
    content: list[str] = []
    calls: dict[int, dict] = {}
    usage, finish, model = Usage(), None, None
    for line in lines:
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if chunk.get("error"):
            raise ModelError(f"stream error: {str(chunk['error'])[:300]}")
        model = chunk.get("model") or model
        if chunk.get("usage"):
            usage = Usage.from_api(chunk["usage"])
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
                if emitted is not None:
                    emitted[0] = True
                on_text(delta["content"])
            for fragment in delta.get("tool_calls") or []:
                slot = calls.setdefault(fragment.get("index", len(calls)), {"id": "", "name": "", "arguments": ""})
                slot["id"] = fragment.get("id") or slot["id"]
                function = fragment.get("function") or {}
                slot["name"] += function.get("name") or ""
                arguments = function.get("arguments")
                if arguments:
                    slot["arguments"] += arguments if isinstance(arguments, str) else json.dumps(arguments)
            finish = choice.get("finish_reason") or finish
    tool_calls = [ToolCall(slot["id"] or f"call_{index}", slot["name"], slot["arguments"])
                  for index, slot in sorted(calls.items())]
    return ModelResponse(content="".join(content), tool_calls=tool_calls, usage=usage,
                         finish_reason=finish, model=model)


class OpenAICompatClient:
    """Minimal HTTP client. No SDK: every request/response field is visible and logged."""

    def __init__(self, config: ProviderConfig, ledger: CostLedger | None = None,
                 pacer: Pacer | None = None, transport: httpx.BaseTransport | None = None):
        self.config = config
        self.ledger = ledger
        self.pacer = pacer or Pacer(config.min_interval_seconds, config.pacing_state_path)
        self._http = httpx.Client(timeout=config.timeout_seconds, transport=transport)

    def close(self) -> None:
        self._http.close()

    def complete(self, messages: list[dict], tools: list[dict] | None = None,
                 stage: str = "agent", max_tokens: int | None = None,
                 tool_choice: str | None = None, on_text: Callable[[str], None] | None = None) -> ModelResponse:
        """One chat completion. With ``on_text`` the response is streamed (SSE) and text deltas
        are forwarded as they arrive; the returned ModelResponse is identical either way."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens or self.config.max_output_tokens,
            **self.config.extra_body,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"
        if on_text:
            payload["stream"] = True
            if self.config.stream_usage:
                payload["stream_options"] = {"include_usage": True}
        headers = {"Authorization": f"Bearer {self.config.api_key()}", "Content-Type": "application/json"}
        url = self.config.base_url.rstrip("/") + "/chat/completions"

        if self.ledger:
            self.ledger.check()
        total_wait = 0.0
        last_error: Exception | None = None
        for attempt in range(1, self.config.retries + 2):
            total_wait += self.pacer.wait_turn()
            started = time.perf_counter()
            emitted = [False]
            try:
                with self._http.stream("POST", url, headers=headers, json=payload) as response:
                    if response.status_code >= 400:
                        text = response.read().decode("utf-8", errors="replace")
                        self._raise_for_status(response, text)  # raises unless retryable
                        last_error = ModelError(f"HTTP {response.status_code}: {text[:300]}")
                        continue
                    if on_text:
                        result = parse_stream(response.iter_lines(), on_text, emitted)
                    else:
                        text = response.read().decode("utf-8", errors="replace")
                        try:
                            body = json.loads(text)
                        except json.JSONDecodeError as exc:
                            raise ModelError(f"non-JSON response: {text[:300]}") from exc
                        result = parse_response(body)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if emitted[0]:  # never replay a half-streamed answer
                    raise ModelError(f"stream interrupted: {type(exc).__name__}: {exc}") from exc
                last_error = ModelError(f"transport error: {type(exc).__name__}: {exc}")
                continue
            result.latency_seconds = time.perf_counter() - started
            result.wait_seconds, result.attempts = total_wait, attempt
            if self.ledger:
                self.ledger.record(result.usage, stage)
            return result
        raise last_error or ModelError("request failed")

    def _raise_for_status(self, response: httpx.Response, text: str) -> None:
        """Raise RateLimitError / ModelError for non-retryable statuses; return for 5xx."""
        if _is_rate_limited(response.status_code, text):
            cooldown = _retry_after(response.headers) or self.config.rate_limit_cooldown_seconds
            self.pacer.block_for(cooldown)
            if self.ledger:
                self.ledger.record_rate_limit()
            raise RateLimitError(f"rate limited (HTTP {response.status_code})", cooldown,
                                 response.status_code, text[:500])
        if response.status_code < 500:
            raise ModelError(f"HTTP {response.status_code}: {text[:500]}")


def build_client(config: ProviderConfig, ledger: CostLedger | None = None) -> OpenAICompatClient:
    return OpenAICompatClient(config, ledger=ledger)
