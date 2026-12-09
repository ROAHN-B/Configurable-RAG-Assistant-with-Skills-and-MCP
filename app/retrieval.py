from dataclasses import dataclass
from datetime import date

from pgvector import Vector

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
    score: float  # cosine similarity, 1.0 = identical direction; higher is better


def _build_query(
    collection: str | None, source: str | None, ingested_after: date | None
) -> tuple[str, list]:
    """Return the WHERE clause and its parameters. Values are always bound, never inlined."""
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
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", params


def search_dense(
    query: str,
    collection: str | None = None,
    top_k: int | None = None,
    source: str | None = None,
    ingested_after: date | None = None,
) -> list[Hit]:                 #Return TOP_K chunks with best fit
    if not query.strip():
        raise ValueError("Query must not be empty")
    if top_k is None:
        top_k = get_settings().top_k
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    where, params = _build_query(collection, source, ingested_after)
    vector = Vector(embed_query(query))
    sql = (
        "SELECT id, collection, source, page, heading, content, embedding <=> %s AS distance "
        f"FROM chunks {where} ORDER BY embedding <=> %s LIMIT %s"
    )
    with get_connection() as conn:
        rows = conn.execute(sql, [vector, *params, vector, top_k]).fetchall()
    return [Hit(r[0], r[1], r[2], r[3], r[4], r[5], 1.0 - r[6]) for r in rows]


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Show the top matching chunks for a question.")
    parser.add_argument("query")
    parser.add_argument("--collection")
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for rank, h in enumerate(search_dense(args.query, args.collection, args.top_k), 1):
        print(f"{rank}. score={h.score:.3f}  {h.source} p.{h.page}  [{h.heading}]")
        print(f"   {h.content[:200].replace(chr(10), ' ')}\n")