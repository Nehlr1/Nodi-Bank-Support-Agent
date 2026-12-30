"""Scripted stand-ins for the Groq client, built from real SDK types."""

import json
from copy import deepcopy
from types import SimpleNamespace

import groq
import httpx
from groq.types.chat import ChatCompletion

_REQUEST = httpx.Request("POST", "https://groq.test/chat/completions")


def reply(content=None, tool_calls=(), tokens_in=10, tokens_out=5):
    """Build a completion. `tool_calls` holds (name, arguments JSON string) pairs."""
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": arguments}}
            for i, (name, arguments) in enumerate(tool_calls)
        ]
    return ChatCompletion.model_validate(
        {
            "id": "fake",
            "object": "chat.completion",
            "created": 0,
            "model": "fake",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if tool_calls else "stop", "message": message}],
            "usage": {
                "prompt_tokens": tokens_in,
                "completion_tokens": tokens_out,
                "total_tokens": tokens_in + tokens_out,
            },
        }
    )


def route(kind="faq", **arguments):
    """Build a completion holding one route_turn call."""
    return reply(tool_calls=[("route_turn", json.dumps({"route": kind, **arguments}))])


def timeout_error():
    return groq.APITimeoutError(request=_REQUEST)


def status_error(status, message="error", **error_fields):
    cls = {400: groq.BadRequestError, 429: groq.RateLimitError, 500: groq.InternalServerError}[status]
    return cls(message, response=httpx.Response(status, request=_REQUEST), body={"error": {"message": message, **error_fields}})


class FakeClient:
    """Return or raise each script item in order, recording every request."""

    def __init__(self, script):
        self._script = list(script)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def with_options(self, **options):
        return self

    def _create(self, **request):
        self.requests.append(deepcopy(request))
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
