import json

import pytest
from fastapi.testclient import TestClient

from app import api, generate
from app.config import Settings
from app.llm import LLMError
from app.retrieval import Hit
from app.rewrite import Rewrite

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

    def fake(question, history=None, collection=None, top_k=None, skill=None):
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
    assert events[0] == ("sources", {"request_id": events[0][1]["request_id"], "citations": [], "skill":None})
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

    def fake(question, history=None, collection=None, top_k=None,skill=None):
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
        ("demo-semantic", "*", "*"),  # "*" searches every collection on purpose
        (None, None, None),  # no default configured: every collection, as before
    ],
)
def test_default_collection_is_used_when_the_request_names_none(client, monkeypatch, default, requested, expected):
    seen = _capture_collection(monkeypatch, default)
    body = {"question": "q", **({"collection": requested} if requested else {})}
    client.post("/chat", json=body)
    assert seen["collection"] == expected

# ---- skills -------------------------------------------------------------------------------

from app.skill_select import Choice  # noqa: E402
from app.skills import SkillRegistry  # noqa: E402


@pytest.fixture
def skills_dir(tmp_path, monkeypatch):
    for name, extra in [("brief", "collection: handbook\ntop_k: 3\n"), ("deep", "")]:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: The {name} skill.\n{extra}---\nBe {name}.", encoding="utf-8"
        )
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "SKILL.md").write_text("no frontmatter", encoding="utf-8")
    registry = SkillRegistry(tmp_path)
    monkeypatch.setattr(api, "get_registry", lambda: registry)
    return registry


def _spy(monkeypatch):
    seen = {}

    def fake(question, history=None, collection=None, top_k=None, skill=None):
        seen.update(collection=collection, skill=skill)
        return generate.Answer("Twenty days [a.pdf, p. 3].", False, hits=[hit()], skill=skill.name if skill else None)

    monkeypatch.setattr(generate, "answer_question", fake)
    return seen


def test_skills_endpoint_lists_skills_and_load_errors(client, skills_dir):
    body = client.get("/skills").json()
    assert [s["name"] for s in body["skills"]] == ["brief", "deep"]
    assert body["skills"][0]["top_k"] == 3
    assert "broken/SKILL.md" in body["errors"]["broken"]


def test_no_skill_requested_means_no_skill(client, skills_dir, monkeypatch):
    seen = _spy(monkeypatch)
    body = client.post("/chat", json={"question": "q"}).json()
    assert seen["skill"] is None and body["skill"] is None and body["skill_auto"] is False


def test_a_named_skill_is_used_and_reported(client, skills_dir, monkeypatch):
    seen = _spy(monkeypatch)
    body = client.post("/chat", json={"question": "q", "skill": "DEEP"}).json()
    assert seen["skill"].name == "deep"
    assert (body["skill"], body["skill_auto"], body["skill_score"]) == ("deep", False, None)


def test_an_unknown_skill_is_a_422_that_lists_the_choices(client, skills_dir):
    for path in ("/chat", "/chat/stream"):
        r = client.post(path, json={"question": "q", "skill": "nope"})
        assert r.status_code == 422
        assert "Unknown skill 'nope'" in r.json()["detail"] and "brief, deep" in r.json()["detail"]


def test_auto_picks_the_best_match_and_reports_the_score(client, skills_dir, monkeypatch):
    seen = _spy(monkeypatch)
    monkeypatch.setattr(api, "choose_skill", lambda question, skills: Choice(skills[0], 0.71, {"brief": 0.71}))
    body = client.post("/chat", json={"question": "q", "skill": "auto"}).json()
    assert seen["skill"].name == "brief"
    assert (body["skill"], body["skill_auto"], body["skill_score"]) == ("brief", True, 0.71)


def test_auto_with_no_good_match_uses_no_skill(client, skills_dir, monkeypatch):
    seen = _spy(monkeypatch)
    monkeypatch.setattr(api, "choose_skill", lambda question, skills: Choice(None, 0.2, {"brief": 0.2}))
    body = client.post("/chat", json={"question": "q", "skill": "auto"}).json()
    assert seen["skill"] is None and body["skill"] is None and body["skill_auto"] is False


@pytest.mark.parametrize(
    "requested, skill, expected",
    [
        (None, "brief", None),  # the skill's own collection applies (the pipeline fills it in)
        (None, "deep", "demo-semantic"),  # no skill collection: the server default
        ("other", "brief", "other"),  # the request's choice beats the skill
        ("*", "brief", "*"),  # "*" beats the skill too
    ],
)
def test_collection_precedence_is_request_then_skill_then_default(client, skills_dir, monkeypatch, requested, skill, expected):
    seen = _spy(monkeypatch)
    monkeypatch.setattr(api, "get_settings", lambda: Settings(_env_file=None, default_collection="demo-semantic"))
    body = {"question": "q", "skill": skill, **({"collection": requested} if requested else {})}
    client.post("/chat", json=body)
    assert seen["collection"] == expected


def test_streaming_reports_the_skill_in_sources_and_done(client, skills_dir, monkeypatch):
    monkeypatch.setattr(generate, "stream_chat", lambda *a, **k: iter(["Twenty days [a.pdf, p. 3]."]))
    monkeypatch.setattr(generate, "expand_hits", lambda hits: hits)
    events = _events(client.post("/chat/stream", json={"question": "q", "skill": "brief"}))
    sources, done = events[0][1], events[-1][1]
    assert sources["skill"] == {"name": "brief", "auto": False, "score": None}
    assert done["skill"] == "brief" and done["skill_auto"] is False


def test_a_request_without_a_skill_streams_a_null_skill(client, skills_dir, monkeypatch):
    monkeypatch.setattr(generate, "stream_chat", lambda *a, **k: iter(["ok [a.pdf, p. 3]."]))
    monkeypatch.setattr(generate, "expand_hits", lambda hits: hits)
    assert _events(client.post("/chat/stream", json={"question": "q"}))[0][1]["skill"] is None

def test_stream_reports_the_rewritten_question_before_the_sources(client, monkeypatch):
    monkeypatch.setattr(generate, "rewrite_question", lambda q, h: Rewrite("How long is the notice period?", True, False, 5, 3, 1.0))
    monkeypatch.setattr(generate, "stream_chat", lambda *a, **k: iter(["Ninety days [a.pdf, p. 3]."]))
    history = [{"role": "user", "content": "What is the notice period?"}, {"role": "assistant", "content": "Ninety days."}]
    events = _events(client.post("/chat/stream", json={"question": "And for managers?", "history": history}))
    assert [e for e, _ in events] == ["rewrite", "sources", "token", "done"]
    assert events[0][1] == {"query": "How long is the notice period?"}
    assert events[-1][1]["rewritten_question"] == "How long is the notice period?"

# ---- DELETE /documents ----------------------------------------------------------------------

def test_delete_document_removes_it(client, monkeypatch):
    calls = []
    monkeypatch.setattr(api.ingest_module, "delete_document", lambda source, collection: calls.append((source, collection)) or True)
    r = client.delete("/documents", params={"collection": "hr", "source": "handbook.pdf"})
    assert r.status_code == 200 and r.json() == {"deleted": True, "collection": "hr", "source": "handbook.pdf"}
    assert calls == [("handbook.pdf", "hr")]


def test_delete_unknown_document_is_404(client, monkeypatch):
    monkeypatch.setattr(api.ingest_module, "delete_document", lambda source, collection: False)
    r = client.delete("/documents", params={"collection": "hr", "source": "nope.pdf"})
    assert r.status_code == 404 and "nope.pdf" in r.json()["detail"]


@pytest.mark.parametrize("params", [{"collection": "hr"}, {"source": "a.pdf"}, {"collection": "bad name!", "source": "a.pdf"}])
def test_delete_document_validates_its_arguments(client, monkeypatch, params):
    monkeypatch.setattr(api.ingest_module, "delete_document", lambda *a: pytest.fail("deleted despite bad input"))
    assert client.delete("/documents", params=params).status_code == 422


def test_delete_document_needs_the_token_when_one_is_set(client, monkeypatch):
    from pydantic import SecretStr
    monkeypatch.setattr(api, "get_settings", lambda: Settings(_env_file=None, api_token=SecretStr("s3cret")))
    monkeypatch.setattr(api.ingest_module, "delete_document", lambda *a: True)
    params = {"collection": "hr", "source": "a.pdf"}
    assert client.delete("/documents", params=params).status_code == 401
    assert client.delete("/documents", params=params, headers={"Authorization": "Bearer s3cret"}).status_code == 200


# ---- /chat/stream uses DEFAULT_COLLECTION ---------------------------------------------------

@pytest.mark.parametrize(
    "default, requested, expected",
    [
        ("demo-semantic", None, "demo-semantic"),  # nothing named: use the default
        ("demo-semantic", "other", "other"),       # a named collection wins
        ("demo-semantic", "*", "*"),               # "*" searches every collection on purpose
        (None, None, None),                        # no default configured: every collection
    ],
)
def test_stream_uses_the_default_collection_when_none_is_named(client, monkeypatch, default, requested, expected):
    seen = {}

    def fake(question, history=None, collection=None, top_k=None, skill=None):
        seen["collection"] = collection
        return iter([("done", generate.Answer("x", refused=False))])

    monkeypatch.setattr(generate, "stream_answer", fake)
    monkeypatch.setattr(api, "get_settings", lambda: Settings(_env_file=None, default_collection=default))
    client.post("/chat/stream", json={"question": "q", **({"collection": requested} if requested else {})})
    assert seen["collection"] == expected

# ---- GET /documents -------------------------------------------------------------------------

def test_documents_lists_a_collection(client, monkeypatch):
    rows = [{"source": "a.pdf", "ingested_at": "2026-12-20T10:00:00+00:00", "chunks": 12}]
    seen = []
    monkeypatch.setattr(api, "list_documents", lambda c: seen.append(c) or rows)
    r = client.get("/documents", params={"collection": "hr"})
    assert r.status_code == 200 and r.json() == {"collection": "hr", "documents": rows} and seen == ["hr"]


@pytest.mark.parametrize("params", [{}, {"collection": "bad name!"}])
def test_documents_validates_the_collection(client, monkeypatch, params):
    monkeypatch.setattr(api, "list_documents", lambda c: pytest.fail("queried despite bad input"))
    assert client.get("/documents", params=params).status_code == 422