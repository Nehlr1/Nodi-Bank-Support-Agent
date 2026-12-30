from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import pytest
from fastapi.testclient import TestClient

from nodi_agent import cli
from nodi_agent.agent import FAQ, Agent, build_agent
from nodi_agent.api import create_app
from nodi_agent.bank import Bank
from nodi_agent.llm import LLM
from nodi_agent.log import Logger
from tests.fakes import FakeClient, route

F05 = f"{FAQ['F05']['localized_answers']['english']} [F05]"


@pytest.fixture
def make_agent(tmp_path):
    def _make(client):
        return Agent(LLM(client, "openai/gpt-oss-120b"), Bank(), Logger(tmp_path / "agent.jsonl"))

    return _make


@pytest.fixture
def api(make_agent):
    return lambda *script: TestClient(create_app(make_agent(FakeClient(script))))


# API


def test_chat_starts_a_session_and_returns_only_the_public_fields(api):
    response = api(route(faq_ids=["F05"])).post("/chat", json={"message": "NPSB limit?"})
    assert response.status_code == 200
    body = response.json()
    assert body.pop("session_id")
    assert body == {"reply": F05, "citations": ["F05"], "handoff": None}


def test_chat_returns_the_handoff_object(api):
    client = api(route("uncertain", escalations=["complaint"], summary="Customer complains."))
    assert client.post("/chat", json={"message": "I want to complain"}).json()["handoff"] == {
        "reason": "complaint",
        "language": "english",
        "summary": "Customer complains.",
        "verified": False,
    }


def test_returned_id_continues_the_conversation(api):
    client = api(route("account", action="balance"), route("continuation"))
    first = client.post("/chat", json={"message": "What is my balance?"}).json()
    second = client.post("/chat", json={"session_id": first["session_id"], "message": "1234567890 482916"}).json()
    assert second["session_id"] == first["session_id"]
    assert "45,250.75" in second["reply"]


def test_each_chat_without_an_id_gets_its_own_session(api):
    client = api(route(faq_ids=["F05"]), route(faq_ids=["F05"]))
    ids = {client.post("/chat", json={"message": "NPSB limit?"}).json()["session_id"] for _ in range(2)}
    assert len(ids) == 2


def test_unknown_session_is_404(api):
    assert api().post("/chat", json={"session_id": "nope", "message": "hi"}).status_code == 404


@pytest.mark.parametrize("message", ["", "   ", "x" * 2001, " " * 2000 + "hi"])
def test_empty_or_long_message_is_422(api, message):
    assert api().post("/chat", json={"message": message}).status_code == 422


def test_message_of_2000_characters_is_accepted(api):
    assert api(route(faq_ids=["F05"])).post("/chat", json={"message": "x" * 1999 + " "}).status_code == 200


def test_requests_on_one_session_do_not_overlap(make_agent):
    class SlowClient(FakeClient):
        """Hold each model call open long enough for another request to enter."""

        def __init__(self, script):
            super().__init__(script)
            self.active, self.overlapped, self.guard = 0, Event(), Lock()

        def _create(self, **request):
            with self.guard:
                self.active += 1
                if self.active > 1:
                    self.overlapped.set()
            self.overlapped.wait(0.3)
            with self.guard:
                self.active -= 1
            return super()._create(**request)

    slow = SlowClient([route(faq_ids=["F05"])] * 3)
    client = TestClient(create_app(make_agent(slow)))
    session_id = client.post("/chat", json={"message": "NPSB limit?"}).json()["session_id"]
    with ThreadPoolExecutor(2) as pool:
        send = lambda _: client.post("/chat", json={"session_id": session_id, "message": "NPSB limit?"}).status_code
        assert list(pool.map(send, range(2))) == [200, 200]
    assert len(slow.requests) == 3
    assert not slow.overlapped.is_set()


# build_agent and CLI


@pytest.mark.parametrize("key", [None, ""])
def test_missing_key_is_a_clear_error(monkeypatch, key):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("GROQ_API_KEY", key)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        build_agent()
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        cli.main([])


def test_cli_prints_reply_and_handoff_then_quits(monkeypatch, capsys, make_agent):
    client = FakeClient([route(faq_ids=["F05"]), route("uncertain", escalations=["complaint"])])
    seen = []
    monkeypatch.setattr(cli, "build_agent", lambda simulate: seen.append(simulate) or make_agent(client))
    lines = iter(["NPSB limit?", "  ", "I want to complain", "/quit", "not read"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    cli.main(["--simulate-primary-failure"])
    out = capsys.readouterr().out
    assert seen == [True]
    assert F05 in out and '"reason": "complaint"' in out
    assert next(lines) == "not read"


def test_cli_exits_on_ctrl_d(monkeypatch, make_agent):
    def end(prompt=""):
        raise EOFError

    monkeypatch.setattr(cli, "build_agent", lambda simulate: make_agent(FakeClient([])))
    monkeypatch.setattr("builtins.input", end)
    cli.main([])


def test_validation_error_does_not_echo_the_message(api):
    response = api().post("/chat", json={"message": "x" * 2000 + " 1234567890 482916"})
    assert response.status_code == 422 and response.json()["detail"][0]["loc"] == ["body", "message"]
    assert "1234567890" not in response.text and "482916" not in response.text


def test_broken_unicode_gives_422(api):
    response = api().post("/chat", content=rb'{"message": "hi \ud800"}', headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_default_models_follow_the_evaluation_choice(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    for name in ("PRIMARY_MODEL", "SECONDARY_MODEL"):
        monkeypatch.delenv(name, raising=False)
    llm = build_agent()._llm
    assert (llm._primary, llm._secondary) == ("qwen/qwen3.8-27b", "openai/gpt-oss-120b")
