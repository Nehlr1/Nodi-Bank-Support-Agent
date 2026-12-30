import json
import os
import re
import subprocess
import sys
from datetime import datetime

import pytest

from nodi_agent.log import Logger, mask


@pytest.mark.parametrize(
    "s",
    ["1234567890", "১২৩৪৫৬৭৮৯০", "1234 567 890", "01711-123456", "+880 (1711) 123456", "1234567890 482916"],
)
def test_mask_removes_every_digit(s):
    assert not re.search(r"\d", mask(f"x {s} y"))


def test_mask_keeps_small_amounts():
    assert mask("BDT 5,000 deducted twice") == "BDT 5,000 deducted twice"


def test_mask_nested_values():
    value = {"a": [1234567890, {"otp": 482916, "n": 3}], "1234567890": ("০১৭১১১২৩৪৫৬", None, True, 1.5)}
    assert mask(value) == {
        "a": ["[ACCOUNT]", {"otp": "[OTP]", "n": 3}],
        "[ACCOUNT]": ["[PHONE]", None, True, 1.5],
    }


def test_mask_preserves_values_when_keys_collide():
    value = {"482916": "first", "[OTP]": "existing", "[OTP]#2": "existing suffix", "654321": "second"}
    assert mask(value) == {
        "[OTP]#3": "first",
        "[OTP]": "existing",
        "[OTP]#2": "existing suffix",
        "[OTP]#4": "second",
    }


def test_event_keeps_metrics_and_drops_everything_else(tmp_path):
    path = tmp_path / "logs" / "agent.jsonl"
    logger = Logger(path)
    logger.event(
        "abcdef",
        "model_call",
        model="openai/gpt-oss-120b",
        tokens_in=123456,
        latency_ms=812.5,
        body="my OTP is 482916",
        arguments={"account_id": "1234567890"},
    )
    logger.event("abcdef", "tool_call", tool="block_card", outcome="failed", tokens_out="482916")
    first, second = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    assert datetime.fromisoformat(first.pop("timestamp")).tzinfo
    assert first.pop("session_id") == second.pop("session_id")
    assert first == {
        "event": "model_call",
        "model": "openai/gpt-oss-120b",
        "tokens_in": 123456,
        "latency_ms": 812.5,
    }
    second.pop("timestamp")
    assert second == {
        "event": "tool_call",
        "tool": "block_card",
        "outcome": "failed",
    }


def test_event_logs_error_code_and_status_without_payloads(tmp_path):
    path = tmp_path / "agent.jsonl"
    logger = Logger(path)
    logger.event("abcdef", "model_call", error="InternalServerError", status=500)
    logger.event("abcdef", "tool_call", error="InternalServerError: sample chat", outcome="balance: BDT 5,000")

    first, second = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    assert first["error"] == "InternalServerError"
    assert first["status"] == 500
    assert "error" not in second
    assert "outcome" not in second


def test_event_drops_non_finite_metrics(tmp_path):
    path = tmp_path / "agent.jsonl"
    Logger(path).event(
        "abcdef",
        "model_call",
        latency_ms=float("inf"),
        cost_usd=float("nan"),
        tokens_out=float("-inf"),
        tokens_in=0,
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    assert {"latency_ms", "cost_usd", "tokens_out"}.isdisjoint(record)
    assert record["tokens_in"] == 0


def test_sdk_debug_logging_stays_off_with_groq_log_set():
    # At DEBUG the Groq SDK logs whole request bodies. A fresh process is needed: the SDK reads GROQ_LOG on import.
    code = (
        "import logging, nodi_agent.log\n"
        "for name in ('groq._base_client', 'httpx', 'httpcore.http11'):\n"
        "    assert not logging.getLogger(name).isEnabledFor(logging.INFO), name"
    )
    subprocess.run([sys.executable, "-c", code], env={**os.environ, "GROQ_LOG": "debug"}, check=True)


def test_session_id_is_logged_as_a_stable_hash(tmp_path):
    # The API accepts the raw ID as proof of a verified session, so the log must not hold it.
    path = tmp_path / "agent.jsonl"
    logger = Logger(path)
    for session_id in ("abcdef", "abcdef", "ghijkl"):
        logger.event(session_id, "handoff")
    text = path.read_text(encoding="utf-8")
    first, again, other = (json.loads(line)["session_id"] for line in text.splitlines())
    assert "abcdef" not in text and first == again != other
