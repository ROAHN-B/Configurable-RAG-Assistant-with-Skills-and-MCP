"""Request tracing: nested, timed spans written as one JSON line per request.

    with tracing.trace("answer_question", collection="demo") as t:
        with tracing.span("retrieve", mode="rerank") as s:
            hits = search(...)
            s.set(hits=len(hits))"""
import contextvars
import json
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.config import get_settings

logger = logging.getLogger("rag.trace")

CONTENT_LIMIT = 300  # characters of question or answer text kept in a trace


@dataclass
class Span:
    name: str
    span_id: int
    parent_id: int | None
    started: float  # time.perf_counter() at the start
    duration_ms: float | None = None
    attrs: dict = field(default_factory=dict)
    error: str | None = None

    def set(self, **attrs) -> None:
        self.attrs.update(attrs)


class Trace:
    def __init__(self, name: str, **attrs) -> None:
        self.trace_id = uuid.uuid4().hex[:16]
        self.started_at = datetime.now(timezone.utc)
        self.spans: list[Span] = []
        self._stack: list[Span] = []
        self.root = self.open(name, **attrs)

    def open(self, name: str, **attrs) -> Span:
        parent = self._stack[-1].span_id if self._stack else None
        span = Span(name, len(self.spans), parent, time.perf_counter(), attrs=dict(attrs))
        self.spans.append(span)
        self._stack.append(span)
        return span

    def close(self, span: Span, error: BaseException | None = None) -> None:
        span.duration_ms = (time.perf_counter() - span.started) * 1000
        if error is not None:
            span.error = f"{type(error).__name__}: {error}"[:300]
        if self._stack and self._stack[-1] is span:
            self._stack.pop()

    def set(self, **attrs) -> None:
        """Attributes of the whole request (outcome, totals)."""
        self.root.set(**attrs)

    def to_dict(self) -> dict:
        origin = self.root.started
        return {
            "trace_id": self.trace_id,
            "name": self.root.name,
            "started_at": self.started_at.isoformat(timespec="milliseconds"),
            "duration_ms": _round(self.root.duration_ms),
            "attrs": self.root.attrs,
            "error": self.root.error,
            "spans": [
                {
                    "id": s.span_id,
                    "parent": s.parent_id,
                    "name": s.name,
                    "start_ms": _round((s.started - origin) * 1000),
                    "duration_ms": _round(s.duration_ms),
                    "attrs": s.attrs,
                    **({"error": s.error} if s.error else {}),
                }
                for s in self.spans[1:]
            ],
        }


_current: contextvars.ContextVar[Trace | None] = contextvars.ContextVar("rag_trace", default=None)


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 1)

def chunk_summaries(hits) -> list[dict]:
    """The retrieved chunks and their scores, as recorded in a trace (no chunk text)."""

    def score(value):
        return None if value is None else round(float(value), 4)

    return [
        {
            "chunk_id": h.chunk_id, "source": h.source, "page": h.page, "page_end": h.page_end,
            "cosine": score(h.score), "rrf": score(h.fused_score), "rerank": score(h.rerank_score),
        }
        for h in hits
    ]

def current_trace() -> Trace | None:
    return _current.get()


@contextmanager
def trace(name: str, **attrs) -> Iterator[Trace | Span]:
    """Start a trace, or join the active one as a span. Emits the trace when the outermost ends."""
    active = _current.get()
    if active is not None:
        with span(name, **attrs) as joined:
            yield joined  # .set() on this span, not on the outer request
        return
    current = Trace(name, **attrs)
    token = _current.set(current)
    error: BaseException | None = None
    try:
        yield current
    except BaseException as exc:  # recorded, then re-raised unchanged
        error = exc
        raise
    finally:
        current.close(current.root, error)
        _current.reset(token)
        _emit(current)


class _NoSpan:
    """Stands in for a span when no trace is active, so callers can always call .set()."""

    def set(self, **attrs) -> None:
        pass


@contextmanager
def span(name: str, **attrs) -> Iterator[Span | _NoSpan]:
    active = _current.get()
    if active is None:
        yield _NoSpan()
        return
    opened = active.open(name, **attrs)
    error: BaseException | None = None
    try:
        yield opened
    except BaseException as exc:
        error = exc
        raise
    finally:
        active.close(opened, error)


def content(value: str, limit: int = CONTENT_LIMIT) -> str:
    """Text to put in a trace: shortened, or only its length when TRACE_CONTENT is off."""
    if not get_settings().trace_content:
        return f"<hidden, {len(value)} chars>"
    return value if len(value) <= limit else value[:limit] + "..."


def _emit(finished: Trace) -> None:
    record = finished.to_dict()
    line = json.dumps(record, ensure_ascii=False, default=str)
    logger.info(line)
    path = get_settings().trace_file
    if not path:
        return
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError as exc:  # tracing must never break a request
        logger.warning("could not write trace file %s: %s", path, exc)

def _one_line(value, limit: int = 60) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."

def format_trace(finished: Trace) -> str:
    """A readable timing tree for the command line."""
    record = finished.to_dict()
    depth = {}
    lines = [f"{record['name']}  {record['duration_ms']} ms  (trace {record['trace_id']})"]
    for s in record["spans"]:
        depth[s["id"]] = depth.get(s["parent"], 0) + 1
        extras = "  ".join(f"{k}={_one_line(v)}" for k, v in s["attrs"].items())
        lines.append(f"{'  ' * depth[s['id']]}{s['name']}  {s['duration_ms']} ms  {extras}".rstrip())
    return "\n".join(lines)


def setup_logging(level: str = "INFO") -> None:
    """Send trace lines (one JSON object each) to stderr. Call once at server start-up."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers[:] = [handler]
    logger.setLevel(level.upper())
    logger.propagate = False