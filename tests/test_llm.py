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