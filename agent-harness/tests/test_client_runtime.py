import json

import httpx
import pytest

from agent_harness.config import ProviderConfig
from agent_harness.llm.client import OpenAICompatClient
from agent_harness.llm.schema import ModelError, RateLimitError
from agent_harness.runtime.budget import CostLedger
from agent_harness.runtime.pacing import Pacer


def completion(content="", tool_calls=None, model="m-reported"):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"model": model, "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7}}


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("HARNESS_API_KEY", "test-key")


def client_for(handler, **cfg):
    config = ProviderConfig(base_url="https://example.test/v1", model="m", **cfg)
    ledger = CostLedger(input_price=1.0, output_price=2.0)
    return OpenAICompatClient(config, ledger=ledger, transport=httpx.MockTransport(handler)), ledger


def test_parses_tool_calls_and_sends_tools():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(200, json=completion(tool_calls=[{"id": "c1", "type": "function", "function": {
            "name": "hybrid_search", "arguments": "{\"query\": \"x\"}"}}]))

    client, ledger = client_for(handler)
    tools = [{"type": "function", "function": {"name": "hybrid_search", "parameters": {"type": "object"}}}]
    response = client.complete([{"role": "user", "content": "hi"}], tools=tools)
    assert seen["tools"] == tools and seen["tool_choice"] == "auto"
    assert response.tool_calls[0].name == "hybrid_search"
    assert response.tool_calls[0].parse_arguments() == {"query": "x"}
    assert response.model == "m-reported"
    assert ledger.snapshot()["model_calls"] == 1
    assert ledger.snapshot()["cost"] == pytest.approx((11 * 1 + 7 * 2) / 1e6)


def test_object_arguments_from_gateway_are_normalised():
    client, _ = client_for(lambda r: httpx.Response(200, json=completion(tool_calls=[
        {"id": "c1", "function": {"name": "t", "arguments": {"a": 1}}}])))
    assert client.complete([{"role": "user", "content": "x"}]).tool_calls[0].parse_arguments() == {"a": 1}


def test_429_with_retry_after_is_rate_limit():
    client, ledger = client_for(lambda r: httpx.Response(429, headers={"retry-after": "42"}, text="slow down"))
    with pytest.raises(RateLimitError) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert info.value.cooldown_seconds == 42
    assert ledger.snapshot()["rate_limited"] == 1 and ledger.snapshot()["model_calls"] == 0


def test_gateway_403_rate_limit_code_is_detected():
    body = json.dumps({"error": {"type": "rate_limit_error", "code": 1007, "message": "请求过于频繁"}})
    client, _ = client_for(lambda r: httpx.Response(403, text=body), rate_limit_cooldown_seconds=1680)
    with pytest.raises(RateLimitError) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert info.value.cooldown_seconds == 1680


def test_plain_403_is_not_retried_or_mislabelled():
    client, _ = client_for(lambda r: httpx.Response(403, text="invalid api key"))
    with pytest.raises(ModelError) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert not isinstance(info.value, RateLimitError)


def test_5xx_is_retried():
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(502, text="bad gateway") if len(attempts) == 1 else httpx.Response(
            200, json=completion("ok"))

    client, _ = client_for(handler, retries=1)
    response = client.complete([{"role": "user", "content": "x"}])
    assert response.content == "ok" and response.attempts == 2


def test_pacer_enforces_interval_and_persists(tmp_path):
    now = [1000.0]
    slept = []
    pacer = Pacer(65, tmp_path / "pace.json", clock=lambda: now[0], sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    assert pacer.wait_turn() == 0
    now[0] += 10
    assert pacer.wait_turn() == pytest.approx(55)
    # a second process sharing the state file also waits
    other = Pacer(65, tmp_path / "pace.json", clock=lambda: now[0], sleep=lambda s: slept.append(s))
    assert other.wait_turn() == pytest.approx(65)


def test_pacer_honours_provider_cooldown():
    now = [0.0]
    pacer = Pacer(0, None, clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    pacer.block_for(300)
    assert pacer.wait_turn() == pytest.approx(300)


def test_ledger_persists(tmp_path):
    from agent_harness.llm.schema import Usage

    path = tmp_path / "ledger.json"
    ledger = CostLedger(max_calls=5, path=path)
    ledger.record(Usage(10, 5), stage="judge")
    reloaded = CostLedger(max_calls=5, path=path)
    assert reloaded.snapshot()["model_calls"] == 1
    assert reloaded.snapshot()["by_stage"]["judge"]["calls"] == 1
