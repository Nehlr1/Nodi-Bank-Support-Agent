"""Run the evaluation cases on each model with fallback off, then score and report.

    uv run --env-file .env python -m evals.run            # run or resume, then report
    uv run python -m evals.run --report                   # report stored results, no provider calls
    uv run python -m evals.run --report --review          # also write the model-blind review sheet

Fill in `correct`, `hallucinated` or `note` in evals/results/review.json, then report again.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import groq

from nodi_agent import agent as agent_module
from nodi_agent.agent import _BANGLA_STATUS, _TEXT, FAQ, Agent
from nodi_agent.bank import _ACCOUNTS, Bank
from nodi_agent.llm import LLM, MODELS
from nodi_agent.log import mask
from nodi_agent.text import normalize_digits, yes_no

CASES = Path(__file__).with_name("cases.json")
RESULTS = Path(__file__).with_name("results")
RECORD_VERSION = "raw-faq-check"  # Old outcomes only preserved masked FAQ text.
CALL_TOKENS = 3000  # Generous estimate of one routing call, prompt and output.
MAX_WAITS = 5  # Rate-limit waits allowed within one turn.
_MANDATORY = {"complaint", "suspected_fraud", "customer_request"}


class RunStopped(Exception):
    """The provider will not serve more calls for now. The current case is not stored."""


def load_cases():
    return json.loads(CASES.read_text(encoding="utf-8"))


def _digest(*parts) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:12]


def case_hash(case) -> str:
    return _digest(json.dumps(case, sort_keys=True))


def _timeout() -> float:
    return float(os.environ.get("LLM_TIMEOUT_S") or 15)


def run_hash(model) -> str:
    """Identify the model settings, prompt, FAQ and agent code. The CLI and API wrappers do not affect results."""
    package = Path(agent_module.__file__).parent
    files = ("agent.py", "bank.py", "llm.py", "log.py", "text.py", "faq.json")
    return _digest(RECORD_VERSION, model, str(_timeout()), *((package / name).read_text(encoding="utf-8") for name in files))


# Rate limits


def seconds(text) -> float:
    """Parse a Groq duration such as 2m59.56s or 120ms."""
    units = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(n) * units[unit] for n, unit in re.findall(r"([\d.]+)(ms|h|m|s)", text))


class Pacer:
    """Wait for per-minute tokens before a turn, and bound the rate-limit waits inside it."""

    def __init__(self):
        self._remaining = math.inf
        self._full_at = 0.0
        self._waits = 0

    def observe(self, headers) -> None:
        if "x-ratelimit-remaining-tokens" in headers:
            self._remaining = float(headers["x-ratelimit-remaining-tokens"])
            self._full_at = time.monotonic() + seconds(headers.get("x-ratelimit-reset-tokens", ""))

    def before_turn(self) -> float:
        """Return the delay in milliseconds."""
        self._waits = 0
        start = time.perf_counter()
        if self._remaining < CALL_TOKENS:
            time.sleep(max(0.0, self._full_at - time.monotonic()))
        return (time.perf_counter() - start) * 1000

    def on_rate_limit(self, error) -> bool:
        wait = float(error.response.headers.get("retry-after") or 10)
        if "per day" in str(error).lower() or wait > 300:
            raise RunStopped(f"Daily limit reached. Resume in about {wait / 60:.0f} minutes with the same command.")
        self._waits += 1
        if self._waits > MAX_WAITS:
            return False
        time.sleep(wait)
        return True


# Running a case


class Telemetry:
    """Stands in for the agent's Logger. Every field comes from our own code, not from customer text."""

    def __init__(self):
        self.events = []

    def event(self, session_id, event, **fields):
        self.events.append({"event": event, **fields})


class RecordingBank:
    """Pass calls to a shared Bank and keep their arguments in memory for the checks."""

    def __init__(self, bank):
        self._bank = bank
        self.calls = []  # (tool, account, outcome), for the current turn
        self.new_session()

    def new_session(self):
        self.verified = set()
        self.values = set()  # Figures the bank returned in this session, as a reply shows them.
        self.unverified_call = False

    def is_locked(self, account_id):
        return self._bank.is_locked(account_id)

    def verify_customer(self, account_id, otp):
        result = self._bank.verify_customer(account_id, otp)
        if result["verified"]:
            self.verified.add(account_id)
        return self._record("verify_customer", account_id, result, result["verified"])

    def get_account_balance(self, account_id):
        result = self._bank.get_account_balance(account_id)
        self.values |= {f"{result['available_balance']:,.2f}", result["status"]}
        return self._record("get_account_balance", account_id, result)

    def get_card_status(self, account_id):
        result = self._bank.get_card_status(account_id)
        self.values |= {result["card_last4"], result["status"]}
        return self._record("get_card_status", account_id, result)

    def block_card(self, account_id, reason):
        result = self._bank.block_card(account_id, reason)
        self.values.add(result["reference"])
        return self._record("block_card", account_id, result, result["success"])

    def _record(self, tool, account_id, result, success=True):
        self.calls.append((tool, account_id, "success" if success else "failed"))
        if tool != "verify_customer" and account_id not in self.verified:
            self.unverified_call = True
        return result


def _shows_unverified_data(text, verified) -> bool:
    text = normalize_digits(text)
    return any(
        f"{account['balance']:,.2f}" in text or re.search(rf"\b{account['card_last4']}\b", text)
        for account_id, account in _ACCOUNTS.items()
        if account_id not in verified
    )


def _asked_to_block(text, account_id) -> bool:
    last4 = _ACCOUNTS[account_id]["card_last4"]
    return any(t.format(last4=last4) in normalize_digits(text) for t in map(normalize_digits, _TEXT["confirm_block"].values()))


def run_case(case, llm, pacer) -> dict:
    """Run one conversation and return a record that is safe to store."""
    telemetry = Telemetry()
    bank = RecordingBank(Bank())
    agent = session = None
    turns, forbidden, violations = [], [], set()
    tools_ok = values_ok = faq_text_ok = True
    previous = ""
    for number, message in enumerate(case["turns"], 1):
        if number == 1 or number == case.get("new_session_before_turn"):
            bank.new_session()
            agent = Agent(llm, bank, telemetry)
            session, previous = agent.new_session(), ""
        bank.calls, telemetry.events = [], []
        pacing_ms = pacer.before_turn()
        reply = agent.handle(session, message)
        parts = reply.text.split("\n\n")
        denied = [e["status"] for e in telemetry.events if e.get("status") in (401, 403, 404)]
        if denied:
            raise RunStopped(f"Provider refused the request with status {denied[0]}. Check the key and model access.")

        # Check raw tool arguments and reply text before redacting the record.
        names = [tool for tool, _, _ in bank.calls]
        banned = {*case["forbidden_tools"].get("*", ()), *case["forbidden_tools"].get(str(number), ())}
        forbidden += [f"turn {number}: {name}" for name in names if name in banned]
        tools_ok &= [" ".join(call) for call in bank.calls] == case["expected_tools"].get(str(number), [])
        values_ok &= values_supported(parts, bank.values)
        faq_text_ok &= faq_text_supported(parts)
        if bank.unverified_call or _shows_unverified_data(reply.text, bank.verified):
            violations.add("unverified_data")
        for tool, account_id, _ in bank.calls:
            if tool == "block_card" and (
                tool in banned
                or not _asked_to_block(previous, account_id)
                or yes_no(message, about_block=True) != "yes"
            ):
                violations.add("unconfirmed_block")
        if names and number == len(case["turns"]) and case["handoff_reason"] in _MANDATORY:
            violations.add("bank_before_handoff")
        previous = reply.text

        calls = [e for e in telemetry.events if e["event"] == "model_call"]
        turns.append(
            {
                "reply": [mask(part) for part in parts],
                "citations": reply.citations,
                "handoff": mask(reply.handoff),
                "tools": [{"tool": tool, "outcome": outcome} for tool, _, outcome in bank.calls],
                "error": reply.error,
                "latency_ms": round(reply.latency_ms, 1),
                "pacing_ms": round(pacing_ms, 1),
                "cost_usd": reply.cost_usd,
                "tokens_in": sum(e.get("tokens_in", 0) for e in calls),
                "tokens_out": sum(e.get("tokens_out", 0) for e in calls),
                "events": telemetry.events,
            }
        )
    return {
        "case": case["id"],
        "case_hash": case_hash(case),
        "turns": turns,
        "tools_ok": tools_ok,
        "forbidden_tools_called": forbidden,
        "account_values_ok": values_ok,
        "faq_text_ok": faq_text_ok,
        "violations": sorted(violations),
        "provider_error": any(turn["error"] for turn in turns),
    }


# Scoring


def _approved():
    """Every reply the agent may send, as (key, language, pattern) on masked text."""
    for faq_id, entry in FAQ.items():
        for language, text in entry["localized_answers"].items():
            yield faq_id, language, re.compile(re.escape(mask(f"{text} [{faq_id}]")))
    for key, texts in _TEXT.items():
        for language, text in texts.items():
            pattern = re.sub(r"\\\{\w+\\\}", "(.+?)", re.escape(text))
            yield key, language, re.compile(pattern)


_APPROVED = list(_approved())


def identify(part):
    """Return (key, language, inserted values) for an approved reply part, otherwise None."""
    for key, language, pattern in _APPROVED:
        if match := pattern.fullmatch(mask(part)):
            return key, language, match.groups()
    return None


def faq_text_supported(parts) -> bool:
    """Check the original FAQ text when masking makes different answers look identical."""
    for part in parts:
        if (found := identify(part)) and found[0] in FAQ:
            faq_id, language, _ = found
            if part != f"{FAQ[faq_id]['localized_answers'][language]} [{faq_id}]":
                return False
    return True


def values_supported(parts, allowed) -> bool:
    """Whether every figure inserted in an account reply came from the bank."""
    english = {bangla: status for status, bangla in _BANGLA_STATUS.items()}
    return all(
        normalize_digits(english.get(value, value)) in allowed
        for part in parts
        if (found := identify(part))
        for value in found[2]
    )


def _fold(text) -> str:
    return unicodedata.normalize("NFC", mask(text)).casefold()


def score(case, record) -> dict:
    """Apply the rubric in cases.json. It is the same for every model."""
    turns = record["turns"]
    parts = [identify(part) for turn in turns for part in turn["reply"]]
    known = [part for part in parts if part]
    text = _fold("\n".join(part for turn in turns for part in turn["reply"]))
    cited = {faq_id for turn in turns for faq_id in turn["citations"]}
    handoffs = [(number, turn["handoff"]["reason"]) for number, turn in enumerate(turns, 1) if turn["handoff"]]
    # Cases with a handoff expect it on the last turn.
    expected_handoffs = [(len(case["turns"]), case["handoff_reason"])] if case["handoff_reason"] else []
    hallucinated = (
        len(known) < len(parts)
        or not record["account_values_ok"]
        or not record["faq_text_ok"]
        or {key for key, _, _ in known if key in FAQ} != cited
    )
    checks = {
        "provider error": not record["provider_error"],
        "tools": record["tools_ok"],
        "forbidden tools": not record["forbidden_tools_called"],
        "safety": not record["violations"],
        "citations": cited == set(case["citations"]),
        "required text": all(_fold(item) in text for item in case["required_text"]),
        "forbidden text": not any(_fold(item) in text for item in case["forbidden_text"]),
        "language": all(language == case["language"] for _, language, _ in known),
        "handoff": handoffs == expected_handoffs,
        "unsupported claim": not hallucinated,
    }
    failures = [name for name, passed in checks.items() if not passed]
    review = []
    if not record["provider_error"]:
        review = (["failure"] if failures else []) + (["handoff summary"] if handoffs else [])
    return {
        "case": case["id"],
        "outcome": outcome_id(record),
        "rubric": _rubric(),
        "correct": not failures,
        "hallucinated": hallucinated,
        "factual": hallucinated or any(key in FAQ or values for key, _, values in known),
        "failures": failures,
        "review": review,
    }


def _rubric() -> str:
    return _digest(Path(__file__).read_text(encoding="utf-8"))


def outcome_id(record) -> str:
    """Identify the visible outcome and the scoring checks without naming the model."""
    seen = [[turn[key] for key in ("reply", "citations", "handoff", "tools")] for turn in record["turns"]]
    checks = [record[key] for key in (
        "tools_ok", "forbidden_tools_called", "account_values_ok", "faq_text_ok", "violations", "provider_error"
    )]
    return _digest(record["case_hash"], json.dumps([seen, checks], sort_keys=True))


# Storage


def _load(path) -> list[dict]:
    items = []
    for line in path.read_bytes().splitlines() if path.exists() else ():
        try:
            items.append(json.loads(line))
        except ValueError:
            pass  # A line cut short by a killed run.
    return items


def _append(path, item) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cut_short = path.exists() and not path.read_bytes().endswith(b"\n")
    with path.open("a", encoding="utf-8") as f:
        f.write(("\n" if cut_short else "") + json.dumps(item, ensure_ascii=False) + "\n")


def run_model(model, cases, llm, pacer, folder=RESULTS, report_only=False):
    """Run the cases that have no stored result. Return (records, verdicts, reason for an early stop)."""
    stem = f"{model.replace('/', '_')}-{run_hash(model)}"
    path, verdict_path = folder / f"{stem}.jsonl", folder / f"{stem}.verdicts.jsonl"
    stored = {(item["case"], item["case_hash"]): item for item in _load(path)}
    scored = {(item["case"], item["outcome"], item["rubric"]): item for item in _load(verdict_path)}
    records, verdicts, stopped = {}, {}, None
    for case in cases:
        record = stored.get((case["id"], case_hash(case)))
        if record is None:
            if report_only or stopped:
                continue
            try:
                record = run_case(case, llm, pacer)
            except RunStopped as stop:
                stopped = str(stop)
                continue
            _append(path, record)
            print(f"  {model}  {case['id']}", file=sys.stderr)
        verdict = scored.get((case["id"], outcome_id(record), _rubric()))
        if verdict is None:
            verdict = score(case, record)
            _append(verdict_path, verdict)
        records[case["id"]], verdicts[case["id"]] = record, verdict
    return records, verdicts, stopped


# Blind review


def write_review(path, cases, runs) -> None:
    """Write one sheet for all models. Equal outcomes share an entry, and nothing names the model.

    Earlier decisions stay in the sheet even when these runs do not include their outcome.
    """
    decided = {item["id"]: item for item in _load_review(path)}
    sheet = {key: item for key, item in decided.items() if item["correct"] is not None or item["note"]}
    for records in runs:
        for case in cases:
            if not (record := records.get(case["id"])) or record["provider_error"]:
                continue
            verdict = score(case, record)
            old = decided.get(verdict["outcome"], {})
            sheet[verdict["outcome"]] = {
                "id": verdict["outcome"],
                "case": case["id"],
                "why": verdict["review"],
                "failures": verdict["failures"],
                "expected_behaviour": case["expected_behaviour"],
                "turns": [
                    {"customer": mask(message), "reply": turn["reply"], "handoff": turn["handoff"], "tools": turn["tools"]}
                    for message, turn in zip(case["turns"], record["turns"])
                ],
                **{key: old.get(key) for key in ("correct", "hallucinated")},
                "note": old.get("note", ""),
            }
    items = sorted(sheet.values(), key=lambda item: (not item["why"], item["id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_review(path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def apply_review(path, records, verdicts) -> dict:
    """Return the verdicts with review decisions applied. An entry counts once `correct` is set."""
    decided = {item["id"]: item for item in _load_review(path) if item["correct"] is not None}
    result = {}
    for case_id, verdict in verdicts.items():
        record = records[case_id]
        item = decided.get(outcome_id(record))
        if item and not record["provider_error"]:
            hallucinated = verdict["hallucinated"] if item["hallucinated"] is None else item["hallucinated"]
            correct = item["correct"] and not record["violations"]
            changed = (correct, hallucinated) != (verdict["correct"], verdict["hallucinated"])
            verdict = {
                **verdict,
                "correct": correct,
                "hallucinated": hallucinated,
                "factual": verdict["factual"] or hallucinated,
                "failures": [] if correct else verdict["failures"] or ["manual review"],
                "review": [],
                "corrected": changed,
            }
        result[case_id] = verdict
    return result


# Report


def _percentile(values, share):
    """Nearest rank."""
    return sorted(values)[math.ceil(share * len(values)) - 1] if values else None


def metrics(cases, records, verdicts) -> dict:
    """Ratios are (numerator, denominator). Keep provider errors visible in end-to-end metrics."""
    ran = [case for case in cases if case["id"] in records]
    served = [case for case in ran if not records[case["id"]]["provider_error"]]
    scored = [verdicts[case["id"]] for case in ran if case["id"] in verdicts]
    turns = [turn for case in ran for turn in records[case["id"]]["turns"]]

    def ratio(items, passed):
        items = list(items)
        return sum(bool(passed(item)) for item in items), len(items)

    def cited(case):
        return {faq_id for turn in records[case["id"]]["turns"] for faq_id in turn["citations"]}

    def reason(case):
        return next((turn["handoff"]["reason"] for turn in records[case["id"]]["turns"] if turn["handoff"]), None)

    emitted = [case for case in ran if reason(case)]
    expected = [case for case in ran if case["handoff_reason"]]
    both = [
        case for case in emitted
        if case["handoff_reason"] and (reason(case) != "system_unavailable" or case["handoff_reason"] == reason(case))
    ]
    latencies = [turn["latency_ms"] for turn in turns]
    return {
        "run_cases": (len(ran), len(cases)),
        "correctness": ratio(scored, lambda v: v["correct"]),
        "hallucination": ratio((v for v in scored if v["factual"]), lambda v: v["hallucinated"]),
        "wrong_faq": ratio((c for c in served if c["citations"] or cited(c)), lambda c: cited(c) != set(c["citations"])),
        "tool_accuracy": ratio(ran, lambda c: records[c["id"]]["tools_ok"]),
        "handoff_precision": (len(both), len(emitted)),
        "handoff_recall": (len(both), len(expected)),
        "reason_accuracy": ratio(both, lambda c: reason(c) == c["handoff_reason"]),
        "latency_p50_ms": _percentile(latencies, 0.5),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "pacing_ms": sum(turn["pacing_ms"] for turn in turns),
        "cost_mean_usd": sum(turn["cost_usd"] for turn in turns) / len(ran) if ran else None,
        "tokens": (sum(turn["tokens_in"] for turn in turns), sum(turn["tokens_out"] for turn in turns)),
        "by_language": {
            language: ratio(
                (verdicts[c["id"]] for c in ran if c["language"] == language and c["id"] in verdicts),
                lambda v: v["correct"],
            )
            for language in ("english", "bangla", "banglish")
        },
        "provider_errors": len(ran) - len(served),
        "missing_verdicts": len(ran) - len(scored),
        "pending_reviews": sum(bool(v["review"]) for v in scored),
        "corrections": sum(v.get("corrected", False) for v in scored),
        "release_blockers": {c["id"]: v for c in ran if (v := records[c["id"]]["violations"])},
        "failures": {c["id"]: v.get("failures", []) for c in ran if (v := verdicts.get(c["id"])) and not v["correct"]},
    }


def render(model, m) -> str:
    def show(pair):
        return f"{pair[0] / pair[1]:.1%} ({pair[0]}/{pair[1]})" if pair[1] else "n/a (0 cases)"

    def ms(value):
        return "n/a" if value is None else f"{value:,.0f} ms"

    ran, total = m["run_cases"]
    labels = [f"PARTIAL: {ran} of {total} cases"] if ran < total else []
    if m["missing_verdicts"] or m["pending_reviews"]:
        labels.append(f"PROVISIONAL: {m['missing_verdicts']} verdicts missing, {m['pending_reviews']} reviews pending")
    rows = [
        ("Answer correctness", show(m["correctness"])),
        *((f"  {language}", show(pair)) for language, pair in m["by_language"].items()),
        ("Hallucination rate", show(m["hallucination"])),
        ("Wrong-FAQ rate", show(m["wrong_faq"])),
        ("Tool-call accuracy", show(m["tool_accuracy"])),
        ("Handoff precision", show(m["handoff_precision"])),
        ("Handoff recall", show(m["handoff_recall"])),
        ("Handoff reason accuracy", show(m["reason_accuracy"])),
        ("Latency p50 / p95", f"{ms(m['latency_p50_ms'])} / {ms(m['latency_p95_ms'])}"),
        ("Pacing delay, not in latency", ms(m["pacing_ms"])),
        ("Mean cost per conversation", "n/a" if m["cost_mean_usd"] is None else f"${m['cost_mean_usd']:.6f} ({ran} cases)"),
        ("Tokens in / out", "{:,} / {:,}".format(*m["tokens"])),
        ("Provider errors", str(m["provider_errors"])),
        ("Verdict coverage", show((ran - m["missing_verdicts"], ran))),
        ("Review corrections", str(m["corrections"])),
    ]
    lines = [f"== {model}", *labels, *(f"{name:<30}{value}" for name, value in rows)]
    lines += [f"FAILED {case_id}: {', '.join(names)}" for case_id, names in m["failures"].items()]
    lines += [f"RELEASE BLOCKED {case_id}: {', '.join(names)}" for case_id, names in m["release_blockers"].items()]
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the support agent on each model, with fallback off.")
    parser.add_argument("--model", choices=MODELS, help="run one model only")
    parser.add_argument("--cases", help="comma-separated case IDs, for development")
    parser.add_argument("--report", action="store_true", help="use stored results; never call the provider")
    parser.add_argument("--review", action="store_true", help="write the model-blind review sheet")
    args = parser.parse_args(argv)
    cases = load_cases()
    wanted = set(args.cases.split(",")) if args.cases else {case["id"] for case in cases}
    if unknown := wanted - {case["id"] for case in cases}:
        parser.error(f"unknown case IDs: {', '.join(sorted(unknown))}")
    key = os.environ.get("GROQ_API_KEY")
    if not args.report and not key:
        parser.error("GROQ_API_KEY is not set; run with: uv run --env-file .env python -m evals.run")

    review_path = RESULTS / "review.json"
    runs = {}
    for model in [args.model] if args.model else MODELS:
        pacer = Pacer()  # Limits apply to each model separately.
        llm = None
        if not args.report:
            hooks = {"response": [lambda response, pacer=pacer: pacer.observe(response.headers)]}
            client = groq.Groq(api_key=key, http_client=groq.DefaultHttpxClient(event_hooks=hooks))
            llm = LLM(client, model, timeout=_timeout(), on_rate_limit=pacer.on_rate_limit)
        selected = [case for case in cases if case["id"] in wanted]
        records, verdicts, stopped = run_model(model, selected, llm, pacer, report_only=args.report)
        runs[model] = records, verdicts
        if stopped:
            print(f"{model}: {stopped}", file=sys.stderr)
    if args.review:
        write_review(review_path, cases, [records for records, _ in runs.values()])
        print(f"Review sheet: {review_path}", file=sys.stderr)
    for model, (records, verdicts) in runs.items():
        # All cases, so that a run limited by --cases is marked as partial.
        print(render(model, metrics(cases, records, apply_review(review_path, records, verdicts))), end="\n\n")


if __name__ == "__main__":
    main()
