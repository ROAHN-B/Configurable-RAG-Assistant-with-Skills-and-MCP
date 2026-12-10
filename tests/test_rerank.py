import pytest

from app import rerank, retrieval
from app.retrieval import Hit


def hit(chunk_id, content="text", heading=None, score=0.5):
    return Hit(chunk_id, "c", "a.pdf", 1, heading, content, score)


class FakeScorer:
    """Scores a pair by how many query words the chunk contains."""

    def __init__(self):
        self.pairs = None

    def predict(self, pairs, **kwargs):
        self.pairs = pairs
        return [sum(w in chunk.lower() for w in q.lower().split()) / 10 for q, chunk in pairs]


def test_orders_by_score_and_attaches_it():
    hits = [hit(1, "nothing relevant"), hit(2, "rag triad dimensions"), hit(3, "rag only")]
    out = rerank.rerank("rag triad dimensions", hits, top_k=3, model=FakeScorer())
    assert [h.chunk_id for h in out] == [2, 3, 1]
    assert out[0].rerank_score == pytest.approx(0.3)
    assert out[0].score == 0.5  # cosine is kept untouched


def test_top_k_cuts_the_list():
    hits = [hit(i, f"word{i} rag") for i in range(5)]
    assert len(rerank.rerank("rag", hits, top_k=2, model=FakeScorer())) == 2


def test_heading_is_part_of_what_the_model_reads():
    scorer = FakeScorer()
    rerank.rerank("q", [hit(1, "body", heading="Title")], top_k=1, model=scorer)
    assert scorer.pairs == [("q", "Title\nbody")]


def test_empty_candidates_and_bad_arguments():
    assert rerank.rerank("q", [], top_k=3, model=FakeScorer()) == []
    with pytest.raises(ValueError, match="empty"):
        rerank.rerank("  ", [hit(1)], model=FakeScorer())
    with pytest.raises(ValueError, match="top_k"):
        rerank.rerank("q", [hit(1)], top_k=0, model=FakeScorer())


def test_ties_keep_the_incoming_order():
    out = rerank.rerank("zzz", [hit(1, "a"), hit(2, "b"), hit(3, "c")], top_k=3, model=FakeScorer())
    assert [h.chunk_id for h in out] == [1, 2, 3]


def test_relevance_prefers_the_reranker_score():
    assert hit(1, score=0.4).relevance == 0.4
    from dataclasses import replace

    assert replace(hit(1, score=0.4), rerank_score=0.9).relevance == 0.9


def test_reranked_search_reranks_the_hybrid_candidates(monkeypatch):
    seen = {}
    candidates = [hit(1), hit(2), hit(3)]

    def fake_hybrid(query, collection, top_k, source, ingested_after, candidate_k):
        seen["hybrid_top_k"] = top_k
        return candidates

    monkeypatch.setattr(retrieval, "search_hybrid", fake_hybrid)
    monkeypatch.setattr(rerank, "rerank", lambda q, hits, k: seen.update(k=k, n=len(hits)) or hits[:k])
    out = retrieval.search_reranked("question", top_k=2, candidate_k=20)
    assert seen == {"hybrid_top_k": 20, "k": 2, "n": 3} and len(out) == 2