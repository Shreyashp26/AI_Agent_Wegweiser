import requests

import wegweiser_core as core


class FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def ok(text):
    return FakeResponse(200, {"choices": [{"message": {"content": text}}]})


def run(monkeypatch, responses, **kwargs):
    """Call ask_llm with a scripted list of responses (or exceptions)."""
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "timeout": timeout})
        item = responses[len(calls) - 1]
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(core.requests, "post", fake_post)
    sleeps = []
    result = core.ask_llm("hi", 10, 0.5, sleep=sleeps.append, **kwargs)
    return result, calls, sleeps


def test_returns_text_on_success(monkeypatch):
    result, calls, _ = run(monkeypatch, [ok("hallo")])
    assert result == "hallo"
    assert len(calls) == 1
    assert calls[0]["timeout"] == 30  # never wait forever


def test_retries_on_server_error_then_succeeds(monkeypatch):
    result, calls, sleeps = run(monkeypatch, [FakeResponse(503), FakeResponse(429), ok("fine")])
    assert result == "fine"
    assert len(calls) == 3
    assert sleeps == [1, 2]  # backoff


def test_retries_on_network_error(monkeypatch):
    result, calls, _ = run(monkeypatch, [requests.ConnectionError(), ok("back")])
    assert result == "back"
    assert len(calls) == 2


def test_gives_up_after_retries_with_friendly_message(monkeypatch):
    result, calls, _ = run(monkeypatch, [FakeResponse(500)] * 3, error_label="checklist")
    assert len(calls) == 3
    assert "Could not fetch the checklist" in result
    assert "500" in result


def test_does_not_retry_client_errors(monkeypatch):
    result, calls, _ = run(monkeypatch, [FakeResponse(401)])
    assert len(calls) == 1
    assert "401" in result


def test_unexpected_reply_shape_does_not_crash(monkeypatch):
    result, _, _ = run(monkeypatch, [FakeResponse(200, {"oops": True})])
    assert "unexpected reply" in result
