import json
import time

import groq
import httpx
import pytest

from nodi_agent.llm import LLM, InvalidGeneration, LLMUnavailable
from nodi_agent.log import Logger
from tests.fakes import FakeClient, reply, status_error, timeout_error

PRIMARY = "openai/gpt-oss-120b"
SECONDARY = "qwen/qwen3.8-27b"
MESSAGES = [{"role": "user", "content": "hello"}]


def models(client):
    return [r["model"] for r in client.requests]


@pytest.mark.parametrize("error, status", [(timeout_error(), None), (status_error(500), 500)])
def test_primary_failure_falls_back_once(error, status):
    client = FakeClient([error, reply("hi")])
    events = []
    result = LLM(client, PRIMARY, SECONDARY).chat(MESSAGES, on_event=lambda name, **f: events.append((name, f)))

    assert (result.model, result.message["content"]) == (SECONDARY, "hi")
    assert models(client) == [PRIMARY, SECONDARY]
    assert [name for name, _ in events] == ["model_call", "fallback", "model_call"]
    assert events[0][1]["error"] == type(error).__name__
    assert events[0][1]["status"] == status


def test_simulated_failure_never_calls_primary():
    client = FakeClient([reply("hi")])
    events = []
    llm = LLM(client, PRIMARY, SECONDARY, simulate_primary_failure=True)
    assert llm.chat(MESSAGES, on_event=lambda name, **f: events.append(name)).model == SECONDARY
    assert models(client) == [SECONDARY]
    assert events.count("fallback") == 1


@pytest.mark.parametrize("fields", [{"usage": None}, {"choices": []}], ids=["missing-usage", "empty-choices"])
def test_incomplete_completion_falls_back(fields):
    incomplete = reply("hi").model_copy(update=fields)
    client = FakeClient([incomplete, reply("hi")])
    events = []
    result = LLM(client, PRIMARY, SECONDARY).chat(MESSAGES, on_event=lambda name, **f: events.append((name, f)))

    assert result.model == SECONDARY
    assert models(client) == [PRIMARY, SECONDARY]
    assert [name for name, _ in events] == ["model_call", "fallback", "model_call"]
    assert events[0][1]["outcome"] == "failed"
    with pytest.raises(LLMUnavailable):
        LLM(FakeClient([incomplete]), PRIMARY).chat(MESSAGES)


def test_both_failing_raises_without_error_body():
    client = FakeClient([timeout_error(), status_error(500, "customer text")])
    with pytest.raises(LLMUnavailable) as caught:
        LLM(client, PRIMARY, SECONDARY).chat(MESSAGES)
    # A chained SDK error would put its body in server tracebacks.
    assert caught.value.__cause__ is None and caught.value.__context__ is None


def test_rejected_tool_call_is_told_apart_from_an_outage():
    # Groq answers 400 with "failed_generation" when the model writes a tool call that breaks the schema.
    rejected = status_error(400, failed_generation="customer text")
    with pytest.raises(InvalidGeneration) as caught:
        LLM(FakeClient([rejected]), PRIMARY).chat(MESSAGES)
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert LLM(FakeClient([rejected, reply("hi")]), PRIMARY, SECONDARY).chat(MESSAGES).model == SECONDARY
    with pytest.raises(LLMUnavailable) as caught:
        LLM(FakeClient([status_error(400)]), PRIMARY).chat(MESSAGES)
    assert not isinstance(caught.value, InvalidGeneration)


def test_no_secondary_raises_without_fallback_event():
    events = []
    with pytest.raises(LLMUnavailable):
        LLM(FakeClient([status_error(500)]), PRIMARY).chat(MESSAGES, on_event=lambda name, **f: events.append(name))
    assert events == ["model_call"]


def test_cost_uses_list_price():
    client = FakeClient([reply("hi", tokens_in=1_000_000, tokens_out=1_000_000)])
    assert LLM(client, PRIMARY).chat(MESSAGES).cost_usd == pytest.approx(1.04)


def test_rate_limit_retries_same_model_and_counts_the_wait():
    client = FakeClient([status_error(429), reply("hi")])

    def wait(error):
        assert error.status_code == 429
        time.sleep(0.03)
        return True

    result = LLM(client, PRIMARY, SECONDARY, on_rate_limit=wait).chat(MESSAGES)
    assert models(client) == [PRIMARY, PRIMARY]
    assert result.latency_ms >= 30


def test_declined_rate_limit_retry_falls_back():
    client = FakeClient([status_error(429), reply("hi")])
    assert LLM(client, PRIMARY, SECONDARY, on_rate_limit=lambda e: False).chat(MESSAGES).model == SECONDARY


def test_requests_hide_reasoning_and_return_tool_calls():
    tools = [{"type": "function", "function": {"name": "route_turn", "parameters": {"type": "object"}}}]
    client = FakeClient([timeout_error(), reply(tool_calls=[("route_turn", '{"faq_ids": ["F05"]}')])])
    message = LLM(client, PRIMARY, SECONDARY).chat(MESSAGES, tools=tools).message

    first, second = client.requests
    assert first["include_reasoning"] is False and "reasoning_format" not in first
    assert second["reasoning_format"] == "hidden" and "include_reasoning" not in second
    assert first["tools"] == second["tools"] == tools
    assert first["temperature"] == second["temperature"] == 0
    assert message["tool_calls"][0]["function"] == {"name": "route_turn", "arguments": '{"faq_ids": ["F05"]}'}


def test_unknown_model_is_rejected_at_startup():
    with pytest.raises(ValueError, match="no-such-model"):
        LLM(FakeClient([]), "no-such-model")


def test_real_sdk_sends_one_request_per_model_and_logs_no_body(tmp_path):
    sent = []

    def handler(request):
        sent.append((json.loads(request.content)["model"], request.extensions["timeout"]["read"]))
        return httpx.Response(500, json={"error": {"message": "customer text"}})

    client = groq.Groq(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    path = tmp_path / "agent.jsonl"
    logger = Logger(path)
    with pytest.raises(LLMUnavailable):
        LLM(client, PRIMARY, SECONDARY, timeout=3).chat(
            MESSAGES, on_event=lambda name, **fields: logger.event("s1", name, **fields)
        )

    assert sent == [(PRIMARY, 3), (SECONDARY, 3)]
    text = path.read_text(encoding="utf-8")
    assert "customer text" not in text
    records = [json.loads(line) for line in text.splitlines()]
    assert [r["event"] for r in records] == ["model_call", "fallback", "model_call"]
    assert records[0]["error"] == "InternalServerError" and records[0]["status"] == 500


@pytest.mark.parametrize("body", ["<html>busy</html>", "{bad", "{}", '{"choices": [{"message": null}]}'])
def test_unreadable_success_response_falls_back(body):
    called = []

    def respond(request):
        called.append(json.loads(request.content)["model"])
        content_type = "text/html" if body.startswith("<") else "application/json"
        return httpx.Response(200, text=body, headers={"content-type": content_type})

    client = groq.Groq(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    with pytest.raises(LLMUnavailable):
        LLM(client, PRIMARY, SECONDARY).chat(MESSAGES)
    assert called == [PRIMARY, SECONDARY]


def test_malformed_primary_call_is_reported_when_the_secondary_is_down():
    client = FakeClient([status_error(400, failed_generation="x"), timeout_error()])
    with pytest.raises(InvalidGeneration):
        LLM(client, PRIMARY, SECONDARY).chat(MESSAGES)


@pytest.mark.parametrize("primary", ["", None])
def test_missing_primary_is_rejected_at_startup(primary):
    with pytest.raises(ValueError):
        LLM(FakeClient([]), primary)


def test_a_tool_call_is_required_only_when_tools_are_given():
    client = FakeClient([reply("hi"), reply("hi")])
    llm = LLM(client, PRIMARY)
    llm.chat(MESSAGES, tools=[{"type": "function", "function": {"name": "x"}}])
    llm.chat(MESSAGES)
    assert client.requests[0]["tool_choice"] == "required" and "tool_choice" not in client.requests[1]
