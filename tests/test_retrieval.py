from datetime import date

import pytest
from pgvector import Vector

from app import retrieval
from app.db import check_database, close_pool, get_connection

COLLECTION = "pytest-retrieval"  # tests only ever touch this collection


def unit(i):
    """A 1024-dim vector pointing along axis i, so similarity between axes is exactly 0."""
    return [1.0 if j == i else 0.0 for j in range(1024)]


# ---- no database needed -------------------------------------------------------------

def test_no_filters_gives_empty_where():
    assert retrieval._build_query(None, None, None) == ("", [])


def test_filters_are_bound_parameters_not_inlined():
    where, params = retrieval._build_query("hr'; DROP TABLE chunks;--", "a.pdf", date(2026, 1, 1))
    assert where == "WHERE collection = %s AND source = %s AND ingested_at >= %s"
    assert params == ["hr'; DROP TABLE chunks;--", "a.pdf", date(2026, 1, 1)]


def test_empty_query_and_bad_top_k_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        retrieval.search_dense("   ")
    with pytest.raises(ValueError, match="top_k"):
        retrieval.search_dense("hello", top_k=0)


# ---- need the real database with pgvector; skipped otherwise -------------------------

@pytest.fixture
def db(monkeypatch):
    try:
        info = check_database()
    except Exception as exc:
        pytest.skip(f"database not available: {exc}")
    if info["pgvector_version"] is None or len(info["tables"]) != 2:
        pytest.skip("database schema not applied")
    _wipe()
    with get_connection() as conn:
        for source, rows in {"a.md": [(1, "alpha", 0), (2, "beta", 1)], "b.md": [(1, "gamma", 2)]}.items():
            doc_id = conn.execute(
                "INSERT INTO documents (collection, source, content_hash) VALUES (%s, %s, 'h') RETURNING id",
                (COLLECTION, source),
            ).fetchone()[0]
            for page, text, axis in rows:
                conn.execute(
                    "INSERT INTO chunks (document_id, collection, source, page, heading, chunk_index, "
                    "content, embedding) VALUES (%s, %s, %s, %s, 'H', 0, %s, %s)",
                    (doc_id, COLLECTION, source, page, text, Vector(unit(axis))),
                )
    yield monkeypatch
    _wipe()
    close_pool()


def _wipe():
    with get_connection() as conn:
        conn.execute("DELETE FROM documents WHERE collection = %s", (COLLECTION,))


def _ask(monkeypatch, axis, **kw):
    monkeypatch.setattr(retrieval, "embed_query", lambda q: unit(axis))
    return retrieval.search_dense("anything", collection=COLLECTION, **kw)


def test_closest_chunk_first_with_similarity_score(db):
    hits = _ask(db, 1)
    assert hits[0].content == "beta"
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(0.0)  # orthogonal vectors


def test_top_k_limits_results(db):
    assert len(_ask(db, 0, top_k=2)) == 2


def test_source_filter(db):
    assert [h.source for h in _ask(db, 0, source="b.md")] == ["b.md"]


def test_date_filter_excludes_old_chunks(db):
    assert _ask(db, 0, ingested_after=date(2999, 1, 1)) == []


def test_collection_filter_isolates_collections(db):
    db.setattr(retrieval, "embed_query", lambda q: unit(0))
    assert retrieval.search_dense("x", collection="no-such-collection") == []