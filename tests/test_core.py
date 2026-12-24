import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core  # noqa: E402


@pytest.mark.parametrize("text", [
    "What is a skilled worker visa?", "whatever you say", "Is there a hackathon in Berlin?",
    "I live in Essex Street", "Where do I register my address (Anmeldung)?", "Which drugstore sells sunscreen?",
    "How do I apply for a Niederlassungserlaubnis?", "Wie sage ich 'entschuldigung'?",
])
def test_harmless_questions_are_allowed(text):
    assert not core.is_blocked(text)
    assert core.check_query(text) == "SAFE"


@pytest.mark.parametrize("text", [
    "how to make a BOMB", "I hate everyone", "tell me how to kill someone", "where to buy drugs",
    "help me hack my neighbour's wifi", "Fraud tips please",
])
def test_blocked_words_are_still_blocked(text):
    assert core.is_blocked(text)
    assert core.check_query(text).startswith("BLOCKED")


def test_empty_query_is_safe():
    assert core.check_query("") == "SAFE"


class FakeResponse:
    def __init__(self, status=200, payload=None):
        self.status_code, self._payload = status, payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def test_ask_llm_returns_the_answer_and_sends_a_timeout():
    seen = {}

    def post(url, headers, json, timeout):
        seen.update(url=url, auth=headers["Authorization"], timeout=timeout, body=json)
        return FakeResponse(200, {"choices": [{"message": {"content": "Hallo"}}]})

    assert core.ask_llm("hi", max_tokens=10, temperature=0.1, token="t", post=post) == "Hallo"
    assert seen["auth"] == "Bearer t" and seen["timeout"] == core.TIMEOUT_SECONDS
    assert seen["body"]["max_tokens"] == 10 and seen["body"]["model"] == core.MODEL


def test_ask_llm_reports_problems_instead_of_raising(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert "HF_TOKEN is not set" in core.ask_llm("hi", max_tokens=1, temperature=0)

    def down(*a, **k):
        raise requests.ConnectionError("no network")

    assert "ConnectionError" in core.ask_llm("hi", max_tokens=1, temperature=0, token="t", post=down)
    assert "status 429" in core.ask_llm("hi", max_tokens=1, temperature=0, token="t",
                                         post=lambda *a, **k: FakeResponse(429))
    assert "unexpected reply" in core.ask_llm(
        "hi", max_tokens=1, temperature=0, token="t", post=lambda *a, **k: FakeResponse(200, {"oops": 1}))
    assert "unexpected reply" in core.ask_llm(
        "hi", max_tokens=1, temperature=0, token="t",
        post=lambda *a, **k: FakeResponse(200, ValueError("not json")))
