from dataclasses import dataclass, replace
from datetime import date

from pgvector import Vector

from app import tracing 
from app.config import get_settings
from app.db import get_connection
from app.embeddings import embed_query


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    collection: str
    source: str
    page: int | None
    heading: str | None
    content: str
    score: float  # cosine similarity to the question, always, whichever search found the chunk
    fused_score: float | None = None  # RRF score; set only by hybrid search (it decides the order)
    page_end: int | None = None  # last page of the chunk; None or equal to page for one page
    rerank_score: float | None = None  # cross-encoder score 0-1; set only by the reranked search
    document_id: int | None = None  # which document the chunk belongs to
    chunk_index: int | None = None  # its position in that document, for finding neighbours

    @property
    def relevance(self) -> float:
        """The best available measure of how well the chunk answers the question.

        The reranker's score when there is one (it reads question and chunk together),
        otherwise the cosine similarity. The refusal threshold applies to this number.
        """
        return self.rerank_score if self.rerank_score is not None else self.score

RRF_K = 60  # smoothing constant from the original RRF paper; rarely needs tuning


def _filters(
    collection: str | None, source: str | None, ingested_after: date | None
) -> tuple[list[str], list]:
    """Metadata conditions and their parameters. Values are always bound, never inlined."""
    clauses, params = [], []
    if collection:
        clauses.append("collection = %s")
        params.append(collection)
    if source:
        clauses.append("source = %s")
        params.append(source)
    if ingested_after:
        clauses.append("ingested_at >= %s")
        params.append(ingested_after)
    return clauses, params


def _build_query(
    collection: str | None, source: str | None, ingested_after: date | None
) -> tuple[str, list]:
    """Return the WHERE clause and its parameters."""
    clauses, params = _filters(collection, source, ingested_after)
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", params


def _check_args(query: str, top_k: int | None) -> int:
    if not query.strip():
        raise ValueError("Query must not be empty")
    if top_k is None:
        top_k = get_settings().top_k
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    return top_k


def _hits(rows: list) -> list[Hit]:
    return [
        Hit(r[0], r[1], r[2], r[3], r[4], r[5], float(r[6]), page_end=r[7], document_id=r[8], chunk_index=r[9])
        for r in rows
    ]


def _dense_candidates(vector: Vector, top_k: int, filters: tuple) -> list[Hit]:
    where, params = _build_query(*filters)
    sql = (
        "SELECT id, collection, source, page, heading, content, 1 - (embedding <=> %s) AS cosine, "
        "page_end, document_id, chunk_index "
        f"FROM chunks {where} ORDER BY embedding <=> %s LIMIT %s"
    )
    with get_connection() as conn:
        return _hits(conn.execute(sql, [vector, *params, vector, top_k]).fetchall())


BM25_K1 = 1.2   # how quickly repeating a word stops adding to the score
BM25_B = 0.75   # how strongly long chunks are penalised


def _bm25_sql(where: str) -> str:
    """Okapi BM25 computed in SQL from Postgres' own tsvector (stemmed, stop words removed).

    Postgres full-text ranking has no inverse document frequency, so a rare word such as
    "trade-off" counts no more than "diffusion". BM25 weights each query word by how rare it
    is in the searched chunks. Statistics (chunk count, average length, document frequency) are
    computed per query over the filtered chunks, which is fine for thousands of chunks but
    would need precomputed statistics at much larger scale.
    Parameters, in order: query text, any filter values, question vector, limit.
    """
    return f"""
WITH q AS (
    SELECT lexeme FROM unnest(to_tsvector('english', %s))
), docs AS (
    SELECT id, content_tsv FROM chunks {where}
), stats AS (
    SELECT count(*)::float8 AS n,
           avg((SELECT sum(array_length(x.positions, 1)) FROM unnest(content_tsv) x))::float8 AS avgdl
    FROM docs
), tf AS (
    SELECT d.id, u.lexeme, array_length(u.positions, 1)::float8 AS tf,
           (SELECT sum(array_length(x.positions, 1)) FROM unnest(d.content_tsv) x)::float8 AS dl
    FROM docs d CROSS JOIN LATERAL unnest(d.content_tsv) u
    WHERE u.lexeme IN (SELECT lexeme FROM q)
), df AS (
    SELECT lexeme, count(*)::float8 AS df FROM tf GROUP BY lexeme
), scored AS (
    SELECT tf.id,
           sum(ln(1 + (stats.n - df.df + 0.5) / (df.df + 0.5))
               * tf.tf * ({BM25_K1} + 1)
               / (tf.tf + {BM25_K1} * (1 - {BM25_B} + {BM25_B} * tf.dl / stats.avgdl))) AS score
    FROM tf JOIN df USING (lexeme) CROSS JOIN stats
    GROUP BY tf.id
)
SELECT c.id, c.collection, c.source, c.page, c.heading, c.content,
       1 - (c.embedding <=> %s) AS cosine, c.page_end, c.document_id, c.chunk_index
FROM scored JOIN chunks c ON c.id = scored.id
ORDER BY scored.score DESC, c.id LIMIT %s
"""


def _sparse_candidates(query: str, vector: Vector, top_k: int, filters: tuple) -> list[Hit]:
    where, params = _build_query(*filters)
    with get_connection() as conn:
        rows = conn.execute(_bm25_sql(where), [query, *params, vector, top_k]).fetchall()
    return _hits(rows)


def fetch_window(document_id: int, low: int, high: int) -> list[Hit]:
    """The chunks of one document with chunk_index from low to high, in reading order."""
    sql = (
        "SELECT id, collection, source, page, heading, content, 0.0 AS cosine, "
        "page_end, document_id, chunk_index FROM chunks "
        "WHERE document_id = %s AND chunk_index BETWEEN %s AND %s ORDER BY chunk_index"
    )
    with get_connection() as conn:
        return _hits(conn.execute(sql, [document_id, low, high]).fetchall())


def rrf_fuse(rankings: list[list[Hit]], top_k: int, k: int = RRF_K) -> list[Hit]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank), rank starting at 1.

    Only positions matter, so lists with incomparable scores (cosine vs. keyword rank) merge
    without any normalisation. A chunk found by several lists rises to the top.
    """
    fused: dict[int, float] = {}
    first_seen: dict[int, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            fused[hit.chunk_id] = fused.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(hit.chunk_id, hit)
    order = sorted(fused, key=lambda cid: -fused[cid])  # stable: ties keep first-seen order
    return [replace(first_seen[cid], fused_score=fused[cid]) for cid in order[:top_k]]


def search_dense(
    query: str,
    collection: str | None = None,
    top_k: int | None = None,
    source: str | None = None,
    ingested_after: date | None = None,
) -> list[Hit]:
    """Return up to top_k chunks by embedding similarity, best first."""
    top_k = _check_args(query, top_k)
    return _dense_candidates(Vector(embed_query(query)), top_k, (collection, source, ingested_after))


def search_sparse(
    query: str,
    collection: str | None = None,
    top_k: int | None = None,
    source: str | None = None,
    ingested_after: date | None = None,
) -> list[Hit]:
    """Keyword (full-text) search, best first. May return fewer than top_k, or nothing."""
    top_k = _check_args(query, top_k)
    return _sparse_candidates(
        query, Vector(embed_query(query)), top_k, (collection, source, ingested_after)
    )


def search_hybrid(
    query: str,
    collection: str | None = None,
    top_k: int | None = None,
    source: str | None = None,
    ingested_after: date | None = None,
    candidate_k: int | None = None,
) -> list[Hit]:
    """Dense and keyword search side by side, merged with RRF. Each hit's `score` stays cosine."""
    top_k = _check_args(query, top_k)
    candidate_k = max(candidate_k or get_settings().candidate_k, top_k)
    with tracing.span("embed_query"):
        vector = Vector(embed_query(query))  # embedded once, used by both searches
    filters = (collection, source, ingested_after)
    with tracing.span("dense_search", candidate_k=candidate_k) as step:
        dense = _dense_candidates(vector, candidate_k, filters)
        step.set(hits=len(dense))
    with tracing.span("sparse_search", candidate_k=candidate_k) as step:
        sparse = _sparse_candidates(query, vector, candidate_k, filters)
        step.set(hits=len(sparse))
    return rrf_fuse([dense, sparse], top_k)


def search_reranked(
    query: str,
    collection: str | None = None,
    top_k: int | None = None,
    source: str | None = None,
    ingested_after: date | None = None,
    candidate_k: int | None = None,
) -> list[Hit]:
    """Hybrid search for candidates, then a cross-encoder picks and orders the best top_k."""
    from app.rerank import rerank  # imported here: rerank.py imports Hit from this module

    top_k = _check_args(query, top_k)
    candidate_k = max(candidate_k or get_settings().candidate_k, top_k)
    candidates = search_hybrid(query, collection, candidate_k, source, ingested_after, candidate_k)
    with tracing.span("rerank",model=get_settings().reranker_model, candidates=len(candidates)):
        return rerank(query,candidates,top_k)


SEARCH_MODES = {
    "dense": search_dense,
    "sparse": search_sparse,
    "hybrid": search_hybrid,
    "rerank": search_reranked,
}


def search(
    query: str,
    collection: str | None = None,
    top_k: int | None = None,
    mode: str | None = None,
    source: str | None = None,
    ingested_after: date | None = None,
) -> list[Hit]:
    """Search with the configured mode (RETRIEVAL_MODE, default hybrid) unless one is given.
    `source` limits the search to one file name, `ingested_after` to documents added on or
    after that date."""
    find = SEARCH_MODES[mode or get_settings().retrieval_mode]
    filters = {}
    if source:
        filters["source"] = source
    if ingested_after:
        filters["ingested_after"] = ingested_after
    return find(query, collection, top_k, **filters)

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Show the top matching chunks for a question.")
    parser.add_argument("query")
    parser.add_argument("--collection")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--mode", choices=sorted(SEARCH_MODES), default="hybrid")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for rank, h in enumerate(SEARCH_MODES[args.mode](args.query, args.collection, args.top_k), 1):
        fused = f" rrf={h.fused_score:.4f}" if h.fused_score is not None else ""
        print(f"{rank}. cosine={h.score:.3f}{fused}  {h.source} p.{h.page}"
              f"{'-' + str(h.page_end) if h.page_end not in (None, h.page) else ''}  [{h.heading}]")
        print(f"   {h.content[:200].replace(chr(10), ' ')}\n")