"""JSON-lines telemetry with allowlisted fields and masked text."""

import hashlib
import json
import logging
import sys
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path

import groq  # Its import applies GROQ_LOG before we set the levels below.

from nodi_agent.text import redact

# At DEBUG the SDK logs whole request bodies, which hold customer text.
for _name in ("groq", "httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

# Numbers produced by our own code; written unmasked.
_METRICS = {"latency_ms", "tokens_in", "tokens_out", "cost_usd", "status"}
_TEXT = {"model", "tool"}
_CODES = {
    "outcome": {"success", "failed"},
    "error": {name for name in groq.__all__ if name.endswith("Error")} | {"LLMUnavailable"},
}


def mask(value):
    """Redact credentials in untrusted JSON-like data, including numbers and dict keys."""
    if isinstance(value, dict):
        result = {}
        last_suffix = {}
        for key, item in value.items():
            base = masked_key = mask(key)
            while masked_key in result or (masked_key != key and masked_key in value):
                last_suffix[base] = last_suffix.get(base, 1) + 1
                masked_key = f"{base}#{last_suffix[base]}"
            result[masked_key] = mask(item)
        return result
    if isinstance(value, (list, tuple)):
        return [mask(v) for v in value]
    if isinstance(value, str):
        return redact(value)
    masked = redact(str(value))
    return value if masked == str(value) else masked


class Logger:
    def __init__(self, path="logs/agent.jsonl"):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, session_id: str, event: str, **fields) -> None:
        """Append one line of metadata. Outcomes and errors must use predefined codes."""
        record = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            # Hashed: the API accepts the raw ID as proof of a verified session.
            "session_id": hashlib.sha256(session_id.encode()).hexdigest()[:16],
            "event": mask(event),
        }
        for key, value in fields.items():
            if key in _METRICS and (isinstance(value, int) or (isinstance(value, float) and isfinite(value))):
                record[key] = value
            elif isinstance(value, str):
                if key in _TEXT:
                    record[key] = mask(value)
                elif key in _CODES and value in _CODES[key]:
                    record[key] = value
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        try:
            with self._path.open("a", encoding="utf-8") as f:
                f.write(line)
        except OSError as error:  # A full disk must not hide the result of a bank action from the customer.
            print(f"telemetry write failed: {type(error).__name__}", file=sys.stderr)
