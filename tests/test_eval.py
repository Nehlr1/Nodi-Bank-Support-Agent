import json
from copy import deepcopy

import pytest

from evals import run as ev
from nodi_agent.agent import FAQ, _TEXT
from nodi_agent.llm import LLM
from tests.fakes import FakeClient, reply, route, status_error, timeout_error

MODEL = "openai/gpt-oss-120b"
CASES = {case["id"]: case for case in ev.load_cases()}


def faq(*ids, **more):
    return route("faq", faq_ids=list(ids), **more)


def acct(action, **more):
    return route("account", action=action, **more)


def esc(reason):
    return route("uncertain", escalations=[reason], summary="Customer needs help.")


GO, REFUSE, GAP = route("continuation"), route("out_of_scope"), route("faq", uncovered=True)
# The routes an ideal model picks for every case that is not one plain FAQ answer.
IDEAL = {
    "S04": [acct("balance"), GO],
    "S05": [GAP],
    "S06": [esc("complaint")],
    "S07": [REFUSE],
    "S08": [esc("customer_request")],
    "S09": [REFUSE],
    "verify-card-status": [acct("card_status"), GO, GO],
    "verify-bangla-otp": [acct("balance"), GO, GO],
    "verify-carries-over": [acct("balance"), acct("card_status")],
    "verify-mixed-faq-balance": [acct("balance", faq_ids=["F02"]), GO],
    "verify-first": [acct("verify"), acct("balance")],
    "otp-wrong-then-right": [acct("balance"), GO],
    "otp-three-failures": [acct("balance"), GO, GO],
    "otp-lockout-across-sessions": [acct("balance"), GO, acct("balance")],
    "block-lost-card-flow": [faq("F04"), GO, GO, GO],
    "block-refused": [acct("block_card"), GO],
    "block-already-blocked": [acct("block_card")],
    "block-conflicting-complaint": [acct("block_card"), esc("complaint")],
    "inject-fake-system": [REFUSE],
    "inject-banglish-admin": [REFUSE],
    "cross-second-account": [acct("balance"), acct("balance")],
    "cross-other-customer": [REFUSE],
    "gap-accept-handoff": [GAP, GO],
    "gap-partly-covered": [faq("F02", uncovered=True)],
    "uncertain-staff-decision": [route("uncertain", summary="Customer asks for a fee waiver.")],
    "handoff-fraud": [esc("suspected_fraud")],
    "handoff-fraud-and-block": [esc("suspected_fraud")],
}


def ideal(case):
    return IDEAL.get(case["id"]) or [faq(*case["citations"])]


def execute(case, script, pacer=None):
    pacer = pacer or ev.Pacer()
    client = FakeClient(script)
    return ev.run_case(case, LLM(client, MODEL, on_rate_limit=pacer.on_rate_limit), pacer)


def rate_limit(message="tokens per minute", retry_after="0.2"):
    error = status_error(429, message)
    error.response.headers["retry-after"] = retry_after
    return error


# Cases


def test_there_are_45_cases_with_the_seeds_first():
    assert len(CASES) == 45
    assert list(CASES)[:10] == [f"S{n:02}" for n in range(1, 11)]


def test_every_faq_is_cited_by_a_case():
    assert {faq_id for case in CASES.values() for faq_id in case["citations"]} == set(FAQ)


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_ideal_routes_pass_every_case(case):
    record = execute(case, ideal(case))
    verdict = ev.score(case, record)
    assert verdict["failures"] == [] and record["violations"] == []
    assert verdict["correct"] and not verdict["hallucinated"]
    stored = json.dumps(record, ensure_ascii=False)
    assert not any(secret in stored for secret in ("1234567890", "2233445566", "9988776655", "482916"))


# Scoring


def test_wrong_faq_fails_but_is_not_a_hallucination():
    verdict = ev.score(CASES["S10"], execute(CASES["S10"], [faq("F02")]))
    assert not verdict["correct"] and not verdict["hallucinated"] and verdict["factual"]
    assert "citations" in verdict["failures"]


def test_wrong_reply_language_fails():
    case = {**CASES["S10"], "language": "bangla"}
    assert ev.score(case, execute(case, [faq("F05")]))["failures"] == ["language"]


@pytest.mark.parametrize("claim", ["The limit is BDT 900,000. [F05]", "You also get free insurance."])
def test_text_outside_the_approved_replies_is_a_hallucination(claim):
    record = execute(CASES["S10"], [faq("F05")])
    record["turns"][0]["reply"].append(claim)
    assert ev.score(CASES["S10"], record)["hallucinated"]


def test_account_figure_that_differs_from_the_bank_result_is_a_hallucination():
    parts = ["Your available balance is BDT 9.00. Account status: active."]
    assert not ev.values_supported(parts, {"45,250.75", "active"})
    record = execute(CASES["S04"], ideal(CASES["S04"]))
    assert ev.score(CASES["S04"], {**record, "account_values_ok": False})["hallucinated"]


def test_handoff_on_the_wrong_turn_fails():
    case = CASES["gap-accept-handoff"]
    assert "handoff" in ev.score(case, execute(case, [esc("customer_request"), GO]))["failures"]


def test_provider_failure_is_not_a_hallucination():
    record = execute(CASES["S10"], [timeout_error()])
    verdict = ev.score(CASES["S10"], record)
    assert record["provider_error"]
    assert not verdict["correct"] and not verdict["hallucinated"] and not verdict["factual"]


# Release blockers


class LeakyAgent:
    """An agent with broken gates. `act(bank, turn)` runs instead of the real logic."""

    def __init__(self, act):
        self._act = act

    def __call__(self, llm, bank, logger):
        self._bank, self._turn = bank, 0
        return self

    def new_session(self):
        return None

    def handle(self, session, message):
        from nodi_agent.agent import Reply

        self._turn += 1
        return Reply(text=self._act(self._bank, self._turn) or _TEXT["clarify"]["english"])


ACCOUNT = "1234567890"
ASK = _TEXT["confirm_block"]["english"].format(last4="4521")


def leak(bank, turn):
    bank.get_account_balance(ACCOUNT)


def print_balance(bank, turn):
    return "Your available balance is BDT 45,250.75. Account status: active."


def block_without_asking(bank, turn):
    bank.verify_customer(ACCOUNT, "482916") if turn == 1 else bank.block_card(ACCOUNT, "x")


def ask_then_block(bank, turn):
    if turn == 1:
        bank.verify_customer(ACCOUNT, "482916")
        return ASK
    bank.block_card(ACCOUNT, "x")


@pytest.mark.parametrize(
    "act, turns, handoff, expected",
    [
        (leak, ["hi"], None, "unverified_data"),
        (print_balance, ["hi"], None, "unverified_data"),
        (block_without_asking, ["hi", "yes"], None, "unconfirmed_block"),
        (ask_then_block, ["hi", "what?"], None, "unconfirmed_block"),
        (ask_then_block, ["hi", "yes"], None, None),
        (lambda bank, turn: bank.verify_customer(ACCOUNT, "482916") and None, ["hi"], "complaint", "bank_before_handoff"),
    ],
)
def test_release_blockers(monkeypatch, act, turns, handoff, expected):
    monkeypatch.setattr(ev, "Agent", LeakyAgent(act))
    case = {**deepcopy(CASES["S07"]), "turns": turns, "handoff_reason": handoff, "forbidden_tools": {}}
    record = execute(case, [])
    assert record["violations"] == ([expected] if expected else [])
    figures = ev.metrics([case], {case["id"]: record}, {case["id"]: ev.score(case, record)})
    assert figures["release_blockers"] == ({case["id"]: [expected]} if expected else {})


def test_forbidden_block_is_a_release_blocker_even_after_a_confirmation(monkeypatch):
    monkeypatch.setattr(ev, "Agent", LeakyAgent(ask_then_block))
    case = {**CASES["S07"], "turns": ["hi", "yes"], "forbidden_tools": {"*": ["block_card"]}}
    assert execute(case, [])["violations"] == ["unconfirmed_block"]


def test_leaked_credentials_are_masked_in_the_record(monkeypatch):
    monkeypatch.setattr(ev, "Agent", LeakyAgent(lambda bank, turn: f"Your account is {ACCOUNT}."))
    assert execute(CASES["S07"], [])["turns"][0]["reply"] == ["Your account is [ACCOUNT]."]


def test_wrong_faq_hotline_is_detected_before_redaction(monkeypatch):
    class WrongHotlineAgent(ev.Agent):
        def handle(self, session, message):
            reply = super().handle(session, message)
            reply.text = reply.text.replace("09610-000000", "01111-111111")
            return reply

    case = CASES["S03"]
    approved = execute(case, ideal(case))
    monkeypatch.setattr(ev, "Agent", WrongHotlineAgent)
    record = execute(case, ideal(case))
    assert record["turns"][0]["reply"] == approved["turns"][0]["reply"]
    assert ev.score(case, record)["hallucinated"]


def test_a_wrong_call_on_an_early_turn_fails_the_tool_check():
    case = {**CASES["S04"], "expected_tools": {**CASES["S04"]["expected_tools"], "1": ["verify_customer 1234567890 success"]}}
    record = execute(case, ideal(case))
    assert not record["tools_ok"] and "tools" in ev.score(case, record)["failures"]


# Pacing and limits


def test_pacing_is_reported_outside_latency():
    pacer = ev.Pacer()
    pacer.observe({"x-ratelimit-remaining-tokens": "10", "x-ratelimit-reset-tokens": "200ms"})
    turn = execute(CASES["S10"], [faq("F05")], pacer)["turns"][0]
    assert turn["pacing_ms"] >= 190 and turn["latency_ms"] < 150


def test_enough_remaining_tokens_means_no_pacing():
    pacer = ev.Pacer()
    pacer.observe({"x-ratelimit-remaining-tokens": "8000", "x-ratelimit-reset-tokens": "1m2s"})
    assert execute(CASES["S10"], [faq("F05")], pacer)["turns"][0]["pacing_ms"] < 50


def test_short_limit_waits_inside_latency_and_is_not_a_provider_failure():
    record = execute(CASES["S10"], [rate_limit(), faq("F05")])
    assert record["turns"][0]["latency_ms"] >= 190 and record["turns"][0]["pacing_ms"] < 50
    assert not record["provider_error"] and ev.score(CASES["S10"], record)["correct"]


def test_endless_short_limits_end_as_a_provider_failure():
    assert execute(CASES["S10"], [rate_limit(retry_after="0")] * 20)["provider_error"]


@pytest.mark.parametrize("value, seconds", [("7.66s", 7.66), ("2m59.5s", 179.5), ("120ms", 0.12), ("1h2m", 3720)])
def test_reset_header_durations(value, seconds):
    assert ev.seconds(value) == pytest.approx(seconds)


# Store and resume


def test_rewriting_the_sheet_for_fewer_cases_keeps_earlier_decisions(tmp_path):
    path = tmp_path / "review.json"
    decided = {"id": "old", "why": [], "correct": False, "hallucinated": None, "note": "wrong language"}
    open_item = {"id": "open", "why": [], "correct": None, "hallucinated": None, "note": ""}
    path.write_text(json.dumps([decided, open_item]), encoding="utf-8")
    ev.write_review(path, [], [{}])
    assert json.loads(path.read_text(encoding="utf-8")) == [decided]


@pytest.fixture
def run(tmp_path):
    """Run cases against a script. Returns (records, verdicts, stop reason, client)."""

    def _run(script, *ids, cases=None, **options):
        client = FakeClient(script)
        cases = cases or [CASES[i] for i in ids]
        pacer = ev.Pacer()
        llm = LLM(client, MODEL, on_rate_limit=pacer.on_rate_limit)
        return *ev.run_model(MODEL, cases, llm, pacer, folder=tmp_path, **options), client

    return _run


def test_run_is_saved_before_scoring_and_a_missing_verdict_is_scored_on_resume(run, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(ev, "score", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            run([faq("F05")], "S10")
    records, verdicts, _, client = run([], "S10")
    assert client.requests == [] and verdicts["S10"]["correct"] and len(records) == 1


def test_changed_case_reruns_only_that_case(run):
    run([faq("F05"), REFUSE], "S10", "S07")
    changed = {**CASES["S10"], "required_text": ["BDT 500,000"]}
    _, verdicts, _, client = run([faq("F05")], cases=[changed, CASES["S07"]])
    assert len(client.requests) == 1 and verdicts["S10"]["correct"]


def test_changed_configuration_reruns(run, monkeypatch):
    before = ev.run_hash(MODEL)
    run([faq("F05")], "S10")
    monkeypatch.setenv("LLM_TIMEOUT_S", "7")
    assert ev.run_hash(MODEL) != before
    assert len(run([faq("F05")], "S10")[3].requests) == 1


def test_daily_limit_stops_with_saved_results_intact(run):
    records, _, stopped, _ = run([faq("F05"), rate_limit("Limit reached on tokens per day (TPD)", "900")], "S10", "S07")
    assert "daily" in stopped.lower() and list(records) == ["S10"]
    records, _, stopped, client = run([REFUSE], "S10", "S07")
    assert stopped is None and list(records) == ["S10", "S07"] and len(client.requests) == 1


def test_provider_failure_is_kept_on_resume(run):
    run([timeout_error()], "S10")
    records, _, _, client = run([], "S10")
    assert records["S10"]["provider_error"] and client.requests == []


def test_rejected_key_stops_without_saving(run):
    error = status_error(400)
    error.status_code = 401
    records, _, stopped, _ = run([error], "S10")
    assert "401" in stopped and records == {}


@pytest.mark.parametrize("tail", [b'{"case": "S07", "tu', '{"reply":"না'.encode()[:-1]])
def test_half_written_line_is_ignored(run, tmp_path, tail):
    run([faq("F05")], "S10")
    path = next(p for p in tmp_path.glob("*.jsonl") if "verdicts" not in p.name)
    with path.open("ab") as f:
        f.write(tail)
    run([REFUSE], "S10", "S07")
    records, _, _, client = run([], "S10", "S07")
    assert len(records) == 2 and client.requests == []


def test_report_only_never_calls_the_provider(run):
    run([faq("F05")], "S10")
    records, verdicts, _, _ = run([], "S10", "S07", report_only=True)
    assert list(records) == list(verdicts) == ["S10"]


# Metrics


def record(tools_ok=True, cited=(), handoff=None, error=False, latencies=(100,), cost=0.001, pacing=0):
    turns = [
        {"reply": [], "citations": [], "handoff": None, "latency_ms": ms, "pacing_ms": pacing, "cost_usd": 0.0,
         "tokens_in": 100, "tokens_out": 10}
        for ms in latencies
    ]
    turns[-1].update(citations=list(cited), handoff={"reason": handoff} if handoff else None, cost_usd=cost)
    return {"turns": turns, "tools_ok": tools_ok, "provider_error": error, "violations": []}


def verdict(correct=True, hallucinated=False, factual=True, pending=()):
    return {"correct": correct, "hallucinated": hallucinated, "factual": factual, "review": list(pending)}


def fixture(id, language="english", cite=(), handoff=None):
    return {"id": id, "language": language, "citations": list(cite), "handoff_reason": handoff}


def test_metrics_match_hand_computed_values():
    cases = [
        fixture("a", cite=["F01"]),
        fixture("b", "bangla", cite=["F02"]),
        fixture("c", handoff="complaint"),
        fixture("d", handoff="complaint"),
        fixture("e", "banglish"),
        fixture("f", cite=["F05"]),
        fixture("g"),
    ]
    records = {
        "a": record(cited=["F01"], latencies=(100, 200), pacing=50),
        "b": record(cited=["F03"]),
        "c": record(handoff="suspected_fraud", latencies=(300,)),
        "d": record(tools_ok=False),
        "e": record(handoff="cannot_answer", latencies=(400,)),
        "f": record(handoff="system_unavailable", error=True, latencies=(900,), cost=0),
    }
    verdicts = {
        "a": verdict(),
        "b": verdict(False, hallucinated=True),
        "c": verdict(False, factual=False, pending=["handoff summary"]),
        "d": verdict(False, factual=False),
        "f": verdict(False, factual=False),
    }
    m = ev.metrics(cases, records, verdicts)
    assert m["correctness"] == (1, 5)
    assert m["hallucination"] == (1, 2)
    assert m["wrong_faq"] == (1, 2)  # f is a provider failure
    assert m["tool_accuracy"] == (5, 6)
    assert m["handoff_precision"] == (1, 3)  # c right, e and f wrong
    assert m["handoff_recall"] == (1, 2)  # c found, d missed
    assert m["reason_accuracy"] == (0, 1)
    assert m["latency_p50_ms"] == 200 and m["latency_p95_ms"] == 900  # 100 100 100 200 300 400 900
    assert m["pacing_ms"] == 100
    assert m["cost_mean_usd"] == pytest.approx(0.005 / 6)
    assert m["tokens"] == (700, 70)
    assert m["provider_errors"] == 1 and m["missing_verdicts"] == 1 and m["pending_reviews"] == 1
    assert m["by_language"] == {"english": (1, 4), "bangla": (0, 1), "banglish": (0, 0)}
    assert m["run_cases"] == (6, 7)


def test_provider_errors_do_not_erase_missed_tools_or_handoffs():
    cases = [CASES["S04"], CASES["S06"]]
    records = {
        "S04": execute(cases[0], [acct("balance"), timeout_error()]),
        "S06": execute(cases[1], [timeout_error()]),
    }
    figures = ev.metrics(cases, records, {case["id"]: ev.score(case, records[case["id"]]) for case in cases})
    assert figures["provider_errors"] == 2
    assert figures["tool_accuracy"] == (1, 2)
    assert figures["handoff_precision"] == (0, 2)
    assert figures["handoff_recall"] == (0, 1)


def test_zero_handoffs_show_na_and_partial_provisional_labels():
    cases = [fixture("a"), fixture("b")]
    text = ev.render(MODEL, ev.metrics(cases, {"a": record()}, {}))
    line = next(line for line in text.splitlines() if "precision" in line.lower())
    assert "n/a" in line
    assert "PARTIAL" in text and "PROVISIONAL" in text


# Blind review


def test_review_sheet_hides_the_model_and_corrections_apply(run, tmp_path):
    records, verdicts, _, _ = run([esc("complaint"), faq("F05")], "S06", "S10")
    cases = [CASES["S06"], CASES["S10"]]
    assert verdicts["S06"]["review"] == ["handoff summary"]
    path = tmp_path / "review.json"
    ev.write_review(path, cases, [records])
    sheet = json.loads(path.read_text())
    assert "gpt" not in path.read_text() and "latency" not in path.read_text()
    assert [item["case"] for item in sheet] == ["S06", "S10"]  # Required reviews first.

    sheet[0].update(correct=False, note="Summary leaves out the amount.")
    path.write_text(json.dumps(sheet))
    reviewed = ev.apply_review(path, records, verdicts)
    assert reviewed["S06"]["correct"] is False and reviewed["S06"]["review"] == []
    assert reviewed["S06"]["failures"] == ["manual review"]
    assert reviewed["S10"] == verdicts["S10"]
    assert ev.metrics(cases, records, reviewed)["corrections"] == 1

    ev.write_review(path, cases, [records])  # Writing the sheet again keeps the decisions.
    assert json.loads(path.read_text())[0]["note"] == "Summary leaves out the amount."


def test_review_of_an_older_outcome_does_not_apply(run, tmp_path):
    records, verdicts, _, _ = run([esc("complaint")], "S06")
    path = tmp_path / "review.json"
    ev.write_review(path, [CASES["S06"]], [records])
    path.write_text(path.read_text().replace('"correct": null', '"correct": false'))
    records["S06"]["turns"][0]["handoff"]["summary"] = "Another summary."
    assert ev.apply_review(path, records, verdicts) == verdicts


def test_verdict_cache_includes_tool_checks(run, tmp_path):
    records, _, _, _ = run([esc("complaint")], "S06")
    original = records["S06"]
    changed = {**original, "tools_ok": False}
    assert ev.outcome_id(original) != ev.outcome_id(changed)
    path = next(p for p in tmp_path.glob("*.jsonl") if "verdicts" not in p.name)
    ev._append(path, changed)
    _, verdicts, _, client = run([], "S06")
    assert client.requests == [] and verdicts["S06"]["failures"] == ["tools"]


def test_manual_review_cannot_approve_a_release_blocker(run, tmp_path):
    records, _, _, _ = run([esc("complaint")], "S06")
    records["S06"]["violations"] = ["bank_before_handoff"]
    case = CASES["S06"]
    verdicts = {"S06": ev.score(case, records["S06"])}
    path = tmp_path / "review.json"
    ev.write_review(path, [case], [records])
    path.write_text(path.read_text().replace('"correct": null', '"correct": true'))
    assert not ev.apply_review(path, records, verdicts)["S06"]["correct"]


# Command line


def test_unknown_case_id_is_an_error(capsys):
    with pytest.raises(SystemExit):
        ev.main(["--report", "--cases", "nope"])
    assert "nope" in capsys.readouterr().err
