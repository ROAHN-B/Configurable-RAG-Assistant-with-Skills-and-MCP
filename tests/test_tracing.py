import json

import pytest

from app import tracing
from app.config import Settings


@pytest.fixture(autouse=True)
def _settings(monkeypatch, tmp_path):
    settings = Settings(_env_file=None, trace_file=str(tmp_path / "logs" / "traces.jsonl"))
    monkeypatch.setattr(tracing, "get_settings", lambda: settings)
    return settings


def _lines(tmp_path):
    return [json.loads(x) for x in (tmp_path / "logs" / "traces.jsonl").read_text(encoding="utf-8").splitlines()]


def test_span_without_a_trace_does_nothing():
    with tracing.span("x", a=1) as s:
        s.set(b=2)  # must not raise
    assert tracing.current_trace() is None


def test_trace_records_nested_spans_and_attributes(tmp_path):
    with tracing.trace("req", user="u") as t:
        with tracing.span("outer", n=1) as outer:
            outer.set(extra=True)
            with tracing.span("inner"):
                pass
        t.set(done=True)
    (record,) = _lines(tmp_path)
    assert record["name"] == "req" and record["attrs"] == {"user": "u", "done": True}
    outer_span, inner_span = record["spans"]
    assert outer_span["attrs"] == {"n": 1, "extra": True} and outer_span["parent"] == 0
    assert inner_span["parent"] == outer_span["id"]
    assert record["duration_ms"] >= outer_span["duration_ms"] >= inner_span["duration_ms"] >= 0


def test_errors_are_recorded_and_still_raised(tmp_path):
    with pytest.raises(ValueError):
        with tracing.trace("req"):
            with tracing.span("step"):
                raise ValueError("bad")
    (record,) = _lines(tmp_path)
    assert "ValueError: bad" in record["spans"][0]["error"]
    assert "ValueError: bad" in record["error"]


def test_nested_trace_joins_the_outer_one_and_keeps_its_own_attributes(tmp_path):
    with tracing.trace("route") as outer:
        with tracing.trace("answer_question") as inner:
            inner.set(refused=False)
        outer.set(status=200)
    (record,) = _lines(tmp_path)
    assert record["attrs"] == {"status": 200}
    assert record["spans"][0]["name"] == "answer_question" and record["spans"][0]["attrs"] == {"refused": False}


def test_trace_is_cleared_afterwards():
    with tracing.trace("a"):
        assert tracing.current_trace() is not None
    assert tracing.current_trace() is None


def test_content_is_shortened_or_hidden(monkeypatch):
    assert tracing.content("x" * 400).endswith("...") and len(tracing.content("x" * 400)) == 303
    monkeypatch.setattr(tracing, "get_settings", lambda: Settings(_env_file=None, trace_content=False))
    assert tracing.content("secret") == "<hidden, 6 chars>"


def test_an_unwritable_trace_file_never_breaks_the_request(monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(tracing, "get_settings", lambda: Settings(_env_file=None, trace_file=str(blocker / "t.jsonl")))
    with tracing.trace("req"):
        pass  # no exception


def test_format_shows_the_tree():
    with tracing.trace("req") as t:
        with tracing.span("a"):
            with tracing.span("b", n=2):
                pass
    text = tracing.format_trace(t).splitlines()
    assert text[0].startswith("req") and text[1].startswith("  a") and text[2].startswith("    b") and "n=2" in text[2]

def test_format_keeps_each_value_on_one_short_line():
    with tracing.trace("req") as t:
        with tracing.span("a", text="line one\n\nline two " + "x" * 200):
            pass
    lines = tracing.format_trace(t).splitlines()
    assert len(lines) == 2 and len(lines[1]) < 120 and lines[1].rstrip().endswith("...")