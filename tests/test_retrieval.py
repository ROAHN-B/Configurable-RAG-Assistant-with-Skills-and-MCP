from datetime import date

import pytest
from pgvector import Vector

from app import retrieval
from app.db import check_database, close_pool, get_connection
from app.config import Settings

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


# ---- hybrid search: no database needed ------------------------------------------------

def _hit(chunk_id, score=0.5):
    return retrieval.Hit(chunk_id, "c", "a.md", 1, "H", f"text {chunk_id}", score)


def test_rrf_score_matches_the_formula():
    fused = retrieval.rrf_fuse([[_hit(1), _hit(2)], [_hit(2), _hit(1)]], top_k=5)
    expected = 1 / 61 + 1 / 62
    assert [h.chunk_id for h in fused] == [1, 2]  # exact tie keeps first-seen order
    assert fused[0].fused_score == pytest.approx(expected)


def test_rrf_rewards_agreement_between_lists():
    dense = [_hit(1), _hit(2), _hit(3)]
    sparse = [_hit(3), _hit(2), _hit(9)]
    fused = retrieval.rrf_fuse([dense, sparse], top_k=5)
    assert fused[0].chunk_id in (2, 3)  # found by both lists beats found by one
    assert {h.chunk_id for h in fused} == {1, 2, 3, 9}


def test_rrf_keeps_one_hit_per_chunk_and_the_cosine_score():
    fused = retrieval.rrf_fuse([[_hit(1, 0.9)], [_hit(1, 0.2)]], top_k=5)
    assert len(fused) == 1 and fused[0].score == 0.9


def test_rrf_respects_top_k_and_empty_input():
    assert len(retrieval.rrf_fuse([[_hit(i) for i in range(10)]], top_k=3)) == 3
    assert retrieval.rrf_fuse([[], []], top_k=3) == []


def test_hybrid_fuses_both_searches_and_embeds_once(monkeypatch):
    calls = []
    monkeypatch.setattr(retrieval, "embed_query", lambda q: calls.append(q) or unit(0))
    monkeypatch.setattr(retrieval, "_dense_candidates", lambda v, k, f: [_hit(1), _hit(2)])
    monkeypatch.setattr(retrieval, "_sparse_candidates", lambda q, v, k, f: [_hit(2), _hit(3)])
    hits = retrieval.search_hybrid("question", top_k=2)
    assert [h.chunk_id for h in hits][0] == 2
    assert len(hits) == 2 and calls == ["question"]


def test_hybrid_survives_an_empty_keyword_side(monkeypatch):
    monkeypatch.setattr(retrieval, "embed_query", lambda q: unit(0))
    monkeypatch.setattr(retrieval, "_dense_candidates", lambda v, k, f: [_hit(1)])
    monkeypatch.setattr(retrieval, "_sparse_candidates", lambda q, v, k, f: [])  # e.g. only stop words
    hits = retrieval.search_hybrid("what is the", top_k=3)
    assert [h.chunk_id for h in hits] == [1]


# ---- keyword and hybrid search against the real database -----------------------------

def _need_fts():
    with get_connection() as conn:
        found = conn.execute(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_name = 'chunks' AND column_name = 'content_tsv'"
        ).fetchone()
    if not found:
        pytest.skip("full-text column missing: re-run db/schema.sql")


def test_sparse_finds_the_chunk_containing_the_word(db):
    _need_fts()
    db.setattr(retrieval, "embed_query", lambda q: unit(0))
    hits = retrieval.search_sparse("where is gamma used?", collection=COLLECTION)
    assert [h.content for h in hits] == ["gamma"]
    assert hits[0].score == pytest.approx(0.0)  # cosine is still reported, axis 2 vs axis 0


def test_sparse_returns_nothing_when_no_word_matches(db):
    _need_fts()
    db.setattr(retrieval, "embed_query", lambda q: unit(0))
    assert retrieval.search_sparse("zzzz qqqq", collection=COLLECTION) == []


def test_sparse_ranks_a_rare_word_above_a_common_one(db):
    _need_fts()
    db.setattr(retrieval, "embed_query", lambda q: unit(0))
    with get_connection() as conn:
        doc_id = conn.execute("SELECT id FROM documents WHERE collection = %s LIMIT 1", (COLLECTION,)).fetchone()[0]
        for text in ("zebra filler", "common filler", "common stuff", "common other"):
            conn.execute(
                "INSERT INTO chunks (document_id, collection, source, page, heading, chunk_index, content, embedding) "
                "VALUES (%s, %s, 'a.md', 1, 'H', 0, %s, %s)",
                (doc_id, COLLECTION, text, Vector(unit(0))),
            )
    hits = retrieval.search_sparse("common zebra", collection=COLLECTION, top_k=4)
    assert hits[0].content == "zebra filler"  # rare in the collection, so it outweighs "common"


def test_sparse_with_only_stop_words_returns_nothing(db):
    _need_fts()
    db.setattr(retrieval, "embed_query", lambda q: unit(0))
    assert retrieval.search_sparse("what is the of", collection=COLLECTION) == []


def test_sparse_respects_collection_and_source_filters(db):
    _need_fts()
    db.setattr(retrieval, "embed_query", lambda q: unit(0))
    assert retrieval.search_sparse("beta", collection="no-such-collection") == []
    assert retrieval.search_sparse("alpha", collection=COLLECTION, source="b.md") == []


def test_hybrid_ranks_a_keyword_match_above_a_semantic_only_match(db):
    _need_fts()
    # The question vector points at "alpha" (axis 0), but the word asked for is "gamma".
    db.setattr(retrieval, "embed_query", lambda q: unit(0))
    hits = retrieval.search_hybrid("gamma", collection=COLLECTION, top_k=3)
    assert {h.content for h in hits} == {"alpha", "beta", "gamma"}
    assert hits[0].content == "gamma"  # found by both lists, so it beats "alpha" (dense only)
    assert all(h.fused_score is not None for h in hits)


def test_search_uses_the_configured_mode(monkeypatch):
    monkeypatch.setattr(retrieval, "get_settings", lambda: Settings(_env_file=None, retrieval_mode="hybrid"))
    seen = []
    monkeypatch.setitem(retrieval.SEARCH_MODES, "dense", lambda q, c, k: seen.append("dense") or [])
    monkeypatch.setitem(retrieval.SEARCH_MODES, "hybrid", lambda q, c, k: seen.append("hybrid") or [])
    retrieval.search("x")
    retrieval.search("x", mode="dense")
    assert seen == ["hybrid", "dense"]