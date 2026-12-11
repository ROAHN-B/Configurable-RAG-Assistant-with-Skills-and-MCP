import json

import pytest

from app import llm
from app.config import Settings


def test_gemini_roles_are_mapped():
    out = llm._to_gemini_contents(
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    )
    assert [m["role"] for m in out] == ["user", "model"]
    assert out[1]["parts"] == [{"text": "a"}]


def test_missing_gemini_key_has_clear_message(monkeypatch):
    monkeypatch.setattr(
        llm, "get_settings",
        lambda: Settings(_env_file=None, llm_provider="gemini", gemini_api_key=None),
    )
    with pytest.raises(llm.LLMError, match="GEMINI_API_KEY"):
        list(llm.stream_chat("sys", [{"role": "user", "content": "hi"}]))


def test_ollama_lines_are_parsed_in_order_and_stop_at_done():
    lines = [
        json.dumps({"message": {"content": "Hel"}, "done": False}),
        "",
        json.dumps({"message": {"content": "lo"}, "done": False}),
        json.dumps({"message": {"content": ""}, "done": True}),
        json.dumps({"message": {"content": "ignored"}, "done": False}),
    ]
    assert "".join(llm._parse_ollama_lines(lines)) == "Hello"


def test_ollama_error_line_raises():
    with pytest.raises(llm.LLMError, match="model not found"):
        list(llm._parse_ollama_lines([json.dumps({"error": "model not found"})]))


def test_ollama_unreachable_has_clear_message(monkeypatch):
    monkeypatch.setattr(
        llm, "get_settings",
        lambda: Settings(_env_file=None, llm_provider="ollama", ollama_base_url="http://127.0.0.1:1"),
    )
    with pytest.raises(llm.LLMError, match="Is it running"):
        list(llm.stream_chat("sys", [{"role": "user", "content": "hi"}]))


# ---- Gemini retry behaviour ---------------------------------------------------------

class _Chunk:
    def __init__(self, text):
        self.text = text


def _fake_gemini(monkeypatch, outcomes):
    """outcomes: one item per request; an exception is raised, a list is streamed."""
    from google import genai

    calls = {"n": 0}

    class Models:
        def generate_content_stream(self, **kwargs):
            outcome = outcomes[calls["n"]]
            calls["n"] += 1
            if isinstance(outcome, Exception):
                raise outcome
            return iter(_Chunk(t) for t in outcome)

    class Client:
        def __init__(self, **kwargs):
            self.models = Models()

    monkeypatch.setattr(genai, "Client", Client)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        llm, "get_settings",
        lambda: Settings(_env_file=None, llm_provider="gemini", gemini_api_key="k"),
    )
    return calls


def _api_error(cls, code):
    return cls(code, {"error": {"message": "boom"}}, None)


def test_busy_gemini_is_retried_then_succeeds(monkeypatch):
    from google.genai import errors

    calls = _fake_gemini(monkeypatch, [_api_error(errors.ServerError, 503), ["ok"]])
    assert llm.complete("sys", [{"role": "user", "content": "hi"}]) == "ok"
    assert calls["n"] == 2


def test_persistent_503_gives_a_busy_message_not_a_key_message(monkeypatch):
    from google.genai import errors

    calls = _fake_gemini(monkeypatch, [_api_error(errors.ServerError, 503)] * 3)
    with pytest.raises(llm.LLMError, match="busy or rate-limited"):
        llm.complete("sys", [{"role": "user", "content": "hi"}])
    assert calls["n"] == llm.MAX_ATTEMPTS


def test_bad_key_or_model_is_not_retried_and_points_at_config(monkeypatch):
    from google.genai import errors

    calls = _fake_gemini(monkeypatch, [_api_error(errors.ClientError, 404)])
    with pytest.raises(llm.LLMError, match="GEMINI_MODEL"):
        llm.complete("sys", [{"role": "user", "content": "hi"}])
    assert calls["n"] == 1


# ---- Dropped connections --------------------------------------------------------------

def _dropped_connection():
    # google-genai raises httpx2.RemoteProtocolError when the server hangs up.
    return type("RemoteProtocolError", (Exception,), {"__module__": "httpx2._exceptions"})("hung up")


def test_dropped_connection_is_retried_then_succeeds(monkeypatch):
    calls = _fake_gemini(monkeypatch, [_dropped_connection(), ["ok"]])
    assert llm.complete("sys", [{"role": "user", "content": "hi"}]) == "ok"
    assert calls["n"] == 2


def test_persistent_dropped_connection_becomes_a_clear_llm_error(monkeypatch):
    calls = _fake_gemini(monkeypatch, [_dropped_connection()] * 3)
    with pytest.raises(llm.LLMError, match="Lost the connection"):
        llm.complete("sys", [{"role": "user", "content": "hi"}])
    assert calls["n"] == llm.MAX_ATTEMPTS


def test_unrelated_errors_are_not_swallowed(monkeypatch):
    _fake_gemini(monkeypatch, [ValueError("bug")])
    with pytest.raises(ValueError):
        llm.complete("sys", [{"role": "user", "content": "hi"}])