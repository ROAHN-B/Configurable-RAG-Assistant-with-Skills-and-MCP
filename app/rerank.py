from dataclasses import replace
from typing import Protocol

from app.config import get_settings
from app.retrieval import Hit


class PairScorer(Protocol):
    def predict(self, pairs: list[tuple[str, str]], **kwargs) -> list[float]: ...


_model: PairScorer | None = None


def _load_model() -> PairScorer:
    """Load the cross-encoder once. The first call downloads the weights (about 2 GB)."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder

        _model = CrossEncoder(get_settings().reranker_model, max_length=512)
    return _model


def chunk_text(hit: Hit) -> str:
    """What the reranker reads: the section title helps judge a chunk whose body is short."""
    return f"{hit.heading}\n{hit.content}" if hit.heading else hit.content


def rerank(
    query: str, hits: list[Hit], top_k: int | None = None, model: PairScorer | None = None
) -> list[Hit]:
    """Return the hits sorted by cross-encoder score, best first, each with rerank_score set."""
    if not query.strip():
        raise ValueError("Query must not be empty")
    if top_k is None:
        top_k = get_settings().top_k
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not hits:
        return []
    scorer = model or _load_model()
    scores = scorer.predict([(query, chunk_text(h)) for h in hits], batch_size=8)
    ranked = sorted(zip(hits, scores), key=lambda pair: -float(pair[1]))  # stable on ties
    return [replace(h, rerank_score=float(s)) for h, s in ranked[:top_k]]


if __name__ == "__main__":
    # Self-test: a relevant passage should outscore an unrelated one. Downloads the model once.
    import sys
    import time

    sys.stdout.reconfigure(encoding="utf-8")
    start = time.perf_counter()
    scorer = _load_model()
    good = "The RAG Triad has three dimensions: context relevance, faithfulness and answer relevance."
    bad = "Cats sleep for most of the day and purr when content."
    s_good, s_bad = scorer.predict([("what are the RAG triad dimensions?", good), ("what are the RAG triad dimensions?", bad)])
    print(f"relevant: {float(s_good):.3f}   unrelated: {float(s_bad):.3f}   took {time.perf_counter() - start:.1f}s")
    sys.exit(0 if s_good > s_bad else 1)