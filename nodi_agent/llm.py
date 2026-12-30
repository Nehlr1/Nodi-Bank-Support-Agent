"""Groq chat calls with fallback to a second model, list-price cost and latency."""

import time
from dataclasses import dataclass

import groq

# Prices are USD per 1M tokens. Each model hides its reasoning text with a different parameter:
# GPT-OSS rejects reasoning_format, and Qwen documents only that one ("raw" with tools is a 400).
# https://console.groq.com/docs/reasoning
MODELS = {
    "openai/gpt-oss-120b": {"price_in": 0.33, "price_out": 0.71, "params": {"include_reasoning": False}},
    "qwen/qwen3.8-27b": {"price_in": 0.80, "price_out": 4.00, "params": {"reasoning_format": "hidden"}},
}


class LLMUnavailable(Exception):
    """No configured model returned a completion."""


class InvalidGeneration(LLMUnavailable):
    """No model gave a usable answer, and Groq rejected at least one tool call as malformed."""


def _rejected_tool_call(error) -> bool:
    body = error.body
    detail = body.get("error") if isinstance(body, dict) else None
    return isinstance(error, groq.BadRequestError) and isinstance(detail, dict) and "failed_generation" in detail


@dataclass(frozen=True)
class Completion:
    message: dict
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: float  # The whole chat() call, including failed attempts and waits.
    cost_usd: float


class LLM:
    def __init__(
        self, client, primary, secondary=None, timeout=15.0, simulate_primary_failure=False, on_rate_limit=None
    ):
        """`on_rate_limit(error)` may wait, then return true to retry the same model. It must bound its retries."""
        for model in (primary, secondary) if secondary else (primary,):
            if model not in MODELS:
                raise ValueError(f"Unknown model {model!r}; add its price and parameters to MODELS")
        # SDK retries would let a slow primary use several timeouts before the fallback.
        self._client = client.with_options(max_retries=0, timeout=timeout)
        self._primary = primary
        self._secondary = secondary
        self._simulate_primary_failure = simulate_primary_failure
        self._on_rate_limit = on_rate_limit

    def chat(self, messages, tools=None, on_event=None) -> Completion:
        """Call the primary, then the secondary. `on_event(name, **fields)` receives metadata only."""
        emit = on_event or (lambda name, **fields: None)
        start = time.perf_counter()
        failures = []
        if not self._simulate_primary_failure:
            completion, failure = self._call(self._primary, messages, tools, emit, start)
            if completion:
                return completion
            failures.append(failure)
        if self._secondary:
            emit("fallback", model=self._secondary)
            completion, failure = self._call(self._secondary, messages, tools, emit, start)
            if completion:
                return completion
            failures.append(failure)
        raise InvalidGeneration if InvalidGeneration in failures else LLMUnavailable

    def _call(self, model, messages, tools, emit, start):
        """Return (completion, None), or (None, exception class) if the model failed."""
        spec = MODELS[model]
        # Temperature 0 keeps routing as repeatable as Groq allows.
        request = {"model": model, "messages": messages, "temperature": 0, **spec["params"]}
        if tools:
            request.update(tools=tools, tool_choice="required")
        while True:
            try:
                response = self._client.chat.completions.create(**request)
                break
            except groq.APIError as error:
                # Class and status only: error bodies can contain customer text.
                emit(
                    "model_call",
                    model=model,
                    outcome="failed",
                    error=type(error).__name__,
                    status=getattr(error, "status_code", None),
                )
                if not (
                    isinstance(error, groq.RateLimitError) and self._on_rate_limit and self._on_rate_limit(error)
                ):
                    return None, InvalidGeneration if _rejected_tool_call(error) else LLMUnavailable
            except ValueError:  # A 200 whose body is not valid JSON.
                response = None
                break

        # The SDK does not validate a 200: the body can be a plain string or lack any field.
        try:
            usage = response.usage
            completion = Completion(
                message=response.choices[0].message.model_dump(
                    include={"role", "content", "tool_calls"}, exclude_none=True
                ),
                model=model,
                tokens_in=usage.prompt_tokens,
                tokens_out=usage.completion_tokens,
                latency_ms=(time.perf_counter() - start) * 1000,
                cost_usd=(usage.prompt_tokens * spec["price_in"] + usage.completion_tokens * spec["price_out"]) / 1e6,
            )
        except (AttributeError, IndexError, TypeError):
            emit("model_call", model=model, outcome="failed", error="LLMUnavailable")
            return None, LLMUnavailable
        emit(
            "model_call",
            model=model,
            outcome="success",
            tokens_in=completion.tokens_in,
            tokens_out=completion.tokens_out,
            latency_ms=completion.latency_ms,
            cost_usd=completion.cost_usd,
        )
        return completion, None
