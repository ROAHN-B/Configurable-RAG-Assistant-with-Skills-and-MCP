import json

import pytest
from fastapi.testclient import TestClient

from app import api, generate
from app.config import Settings
from app.llm import LLMError
from app.retrieval import Hit


def hit(source="a.pdf", page=3, score=0.8, content="Employees get 20 days.", page_end=None):
    return Hit(1, "demo", source, page, "Leave", content, score, page_end=page_end)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        generate, "get_settings", lambda: Settings(_env_file=None, refusal_threshold=0.5)
    )
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit(), hit(source="b.pdf", page=9, content="Other")])
    return TestClient(api.app)


def _events(response):
    """Parse a server-sent-events body into [(event, data), ...]."""
    out = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        out.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


# ---- /chat ----------------------------------------------------------------------------

def test_chat_returns_answer_citations_and_marks_the_cited_ones(client, monkeypatch):
    monkeypatch.setattr(generate, "complete", lambda *a, **k: "Twenty days [a.pdf, p. 3].")
    r = client.post("/chat", json={"question": "How many leave days?"})
    body = r.json()
    assert r.status_code == 200 and not body["refused"]
    assert body["answer"] == "Twenty days [a.pdf, p. 3]."
    assert [(c["label"], c["cited"]) for c in body["citations"]] == [("a.pdf, p. 3", True), ("b.pdf, p. 9", False)]
    assert body["unverified_citations"] == [] and body["usage"]["prompt_tokens"] > 0
    assert set(body["timings_ms"]) == {"retrieval", "generation", "total"}


def test_chat_passes_history_and_options_to_the_pipeline(client, monkeypatch):
    seen = {}

    def fake(question, history=None, collection=None, top_k=None):
        seen.update(question=question, history=history, collection=collection, top_k=top_k)
        return generate.Answer("x", refused=False)

    monkeypatch.setattr(generate, "answer_question", fake)
    client.post("/chat", json={
        "question": "q", "collection": "demo", "top_k": 3,
        "history": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
    })
    assert seen == {"question": "q", "collection": "demo", "top_k": 3,
                    "history": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}


def test_refusal_has_no_citations(client, monkeypatch):
    monkeypatch.setattr(generate, "complete", lambda *a, **k: "Not found in the documents.")
    body = client.post("/chat", json={"question": "CEO salary?"}).json()
    assert body["refused"] and body["citations"] == []


def test_weak_evidence_is_refused_without_calling_the_model(client, monkeypatch):
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit(score=0.1)])
    monkeypatch.setattr(generate, "complete", lambda *a, **k: pytest.fail("LLM was called"))
    body = client.post("/chat", json={"question": "anything?"}).json()
    assert body["refused"] and body["answer"] == generate.NOT_FOUND


@pytest.mark.parametrize(
    "payload",
    [{}, {"question": ""}, {"question": "q", "top_k": 0}, {"question": "q", "history": [{"role": "bot", "content": "x"}]}],
)
def test_bad_requests_are_rejected(client, payload):
    assert client.post("/chat", json=payload).status_code == 422


def test_llm_failure_is_a_502_with_the_request_id(client, monkeypatch):
    def boom(*a, **k):
        raise LLMError("Gemini is busy")

    monkeypatch.setattr(generate, "complete", boom)
    r = client.post("/chat", json={"question": "q"}, headers={"X-Request-ID": "abc123"})
    assert r.status_code == 502 and r.json() == {"detail": "Gemini is busy", "request_id": "abc123"}


def test_request_id_is_generated_or_echoed(client, monkeypatch):
    monkeypatch.setattr(generate, "complete", lambda *a, **k: "ok")
    assert client.post("/chat", json={"question": "q"}, headers={"X-Request-ID": "mine"}).headers["X-Request-ID"] == "mine"
    assert len(client.post("/chat", json={"question": "q"}).headers["X-Request-ID"]) == 12


# ---- /chat/stream ---------------------------------------------------------------------

def test_stream_sends_sources_then_tokens_then_done(client, monkeypatch):
    monkeypatch.setattr(generate, "stream_chat", lambda *a, **k: iter(["Twenty ", "days ", "[a.pdf, p. 3]."]))
    r = client.post("/chat/stream", json={"question": "How many days?"})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _events(r)
    assert [e for e, _ in events] == ["sources", "token", "token", "token", "done"]
    assert [c["label"] for c in events[0][1]["citations"]] == ["a.pdf, p. 3", "b.pdf, p. 9"]
    assert "".join(d["text"] for e, d in events if e == "token") == "Twenty days [a.pdf, p. 3]."
    done = events[-1][1]
    assert done["answer"] == "Twenty days [a.pdf, p. 3]." and done["cited"] == [0] and not done["refused"]
    assert done["usage"]["prompt_tokens"] > 0 and "citations" not in done


def test_stream_refusal_has_no_sources(client, monkeypatch):
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit(score=0.1)])
    events = _events(client.post("/chat/stream", json={"question": "q"}))
    assert events[0] == ("sources", {"request_id": events[0][1]["request_id"], "citations": []})
    assert events[-1][0] == "done" and events[-1][1]["refused"] and events[-1][1]["cited"] == []


def test_stream_reports_a_model_failure_as_an_event(client, monkeypatch):
    def boom(*a, **k):
        raise LLMError("Gemini is busy")
        yield  # makes this a generator

    monkeypatch.setattr(generate, "stream_chat", boom)
    events = _events(client.post("/chat/stream", json={"question": "q"}))
    assert events[-1][0] == "error" and events[-1][1]["message"] == "Gemini is busy"


# ---- /health and /collections -----------------------------------------------------------

def test_health_ok(client, monkeypatch):
    monkeypatch.setattr(api, "check_database", lambda: {"pgvector_version": "0.8", "tables": ["chunks", "documents"]})
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"]["tables"] == ["chunks", "documents"]
    assert {"provider", "model"} <= set(body["llm"])


def test_health_reports_a_down_database_with_503(client, monkeypatch):
    def down():
        raise RuntimeError("Could not connect to the database at localhost:5432/rag.")

    monkeypatch.setattr(api, "check_database", down)
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "degraded" and "Could not connect" in r.json()["database_error"]


def test_collections_lists_what_is_ingested(client, monkeypatch):
    rows = [{"name": "demo", "documents": 4, "chunks": 133, "last_ingested": "2026-12-11T10:00:00+00:00"}]
    monkeypatch.setattr(api, "list_collections", lambda: rows)
    assert client.get("/collections").json() == {"collections": rows}


def test_cors_allows_the_ui_origin(client):
    r = client.options(
        "/chat", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"}
    )
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_startup_warms_up_and_health_reports_it(monkeypatch):
    monkeypatch.setattr(api, "_warm_up", lambda app: setattr(app.state, "status", {"database": True, "embedding_model": True, "reranker": None}))
    monkeypatch.setattr(api, "check_database", lambda: {"pgvector_version": "0.8", "tables": []})
    with TestClient(api.app) as started:  # entering the client runs the lifespan
        assert started.get("/health").json()["models_loaded"]["embedding_model"] is True

def _capture_collection(monkeypatch, default):
    seen = {}

    def fake(question, history=None, collection=None, top_k=None):
        seen["collection"] = collection
        return generate.Answer("x", refused=False)

    monkeypatch.setattr(generate, "answer_question", fake)
    monkeypatch.setattr(api, "get_settings", lambda: Settings(_env_file=None, default_collection=default))
    return seen


@pytest.mark.parametrize(
    "default, requested, expected",
    [
        ("demo-semantic", None, "demo-semantic"),  # nothing named: use the default
        ("demo-semantic", "other", "other"),  # a named collection wins
        ("demo-semantic", "*", None),  # "*" searches every collection on purpose
        (None, None, None),  # no default configured: every collection, as before
    ],
)
def test_default_collection_is_used_when_the_request_names_none(client, monkeypatch, default, requested, expected):
    seen = _capture_collection(monkeypatch, default)
    body = {"question": "q", **({"collection": requested} if requested else {})}
    client.post("/chat", json=body)
    assert seen["collection"] == expected

def test_collections_lists_what_is_ingested(client, monkeypatch):
    rows = [{"name": "demo", "documents": 4, "chunks": 133, "last_ingested": "2026-12-11T10:00:00+00:00"}]
    monkeypatch.setattr(api, "list_collections", lambda: rows)
    monkeypatch.setattr(api, "get_settings", lambda: Settings(_env_file=None, default_collection="demo"))
    assert client.get("/collections").json() == {"collections": rows, "default": "demo"}