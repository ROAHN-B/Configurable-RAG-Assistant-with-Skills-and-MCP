"""Feedback: the /feedback endpoints (storage faked) and the SQL (real database, skipped if absent)."""
import pytest
from fastapi.testclient import TestClient

from app import api, feedback
from app.db import check_database, get_connection


@pytest.fixture
def client():
    return TestClient(api.app)


# ---- API, storage faked ---------------------------------------------------------------

def test_posting_feedback_stores_it(client, monkeypatch):
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return 7

    monkeypatch.setattr(feedback, "save_feedback", fake)
    r = client.post("/feedback", json={
        "request_id": "abc123", "rating": "down", "comment": "wrong page",
        "question": "q", "answer": "a", "collection": "demo", "skill": "precise-answer",
    })
    assert r.status_code == 200 and r.json() == {"id": 7, "request_id": "abc123", "rating": "down"}
    assert seen == {"request_id": "abc123", "rating": "down", "comment": "wrong page",
                    "question": "q", "answer": "a", "collection": "demo", "skill": "precise-answer"}


def test_only_a_request_id_and_a_rating_are_required(client, monkeypatch):
    monkeypatch.setattr(feedback, "save_feedback", lambda **kw: 1)
    assert client.post("/feedback", json={"request_id": "x", "rating": "up"}).status_code == 200


@pytest.mark.parametrize("body", [
    {"rating": "up"},                                  # no request id
    {"request_id": "", "rating": "up"},                # empty request id
    {"request_id": "x", "rating": "meh"},              # not up or down
    {"request_id": "x", "rating": "up", "comment": "c" * 2001},
])
def test_bad_feedback_is_rejected(client, monkeypatch, body):
    monkeypatch.setattr(feedback, "save_feedback", lambda **kw: 1)
    assert client.post("/feedback", json=body).status_code == 422


def test_listing_passes_the_filters_and_rejects_bad_ones(client, monkeypatch):
    seen = {}

    def fake(limit, rating):
        seen.update(limit=limit, rating=rating)
        return {"up": 0, "down": 0, "items": []}

    monkeypatch.setattr(feedback, "list_feedback", fake)
    assert client.get("/feedback?limit=5&rating=down").json() == {"up": 0, "down": 0, "items": []}
    assert seen == {"limit": 5, "rating": "down"}
    assert client.get("/feedback?rating=meh").status_code == 422
    assert client.get("/feedback?limit=0").status_code == 422


def test_the_module_refuses_a_bad_rating_before_touching_the_database():
    with pytest.raises(ValueError, match="rating must be"):
        feedback.save_feedback("x", "meh")
    with pytest.raises(ValueError, match="request_id is required"):
        feedback.save_feedback("  ", "up")
    with pytest.raises(ValueError, match="rating must be"):
        feedback.list_feedback(rating="meh")


# ---- needs the real database (docker compose up -d); skipped otherwise -----------------

@pytest.fixture
def db():
    try:
        check_database()
    except Exception as exc:
        pytest.skip(f"database not available: {exc}")
    feedback._ready = False
    _wipe()
    yield
    _wipe()


def _wipe():
    with get_connection() as conn:
        feedback._ensure_table(conn)
        conn.execute("DELETE FROM feedback WHERE request_id LIKE 'test-%'")


def test_rating_twice_replaces_the_first_rating(db):
    first = feedback.save_feedback("test-1", "up", question="q", answer="a")
    second = feedback.save_feedback("test-1", "down", comment="actually wrong", question="q", answer="a")
    assert first == second
    items = [i for i in feedback.list_feedback(500)["items"] if i["request_id"] == "test-1"]
    assert len(items) == 1 and items[0]["rating"] == "down" and items[0]["comment"] == "actually wrong"


def test_totals_and_the_rating_filter(db):
    before = feedback.list_feedback(1)
    feedback.save_feedback("test-a", "up")
    feedback.save_feedback("test-b", "down")
    after = feedback.list_feedback(500, rating="down")
    assert feedback.list_feedback(1)["up"] == before["up"] + 1
    assert feedback.list_feedback(1)["down"] == before["down"] + 1
    assert all(i["rating"] == "down" for i in after["items"])