import hashlib
import json
import logging
from dataclasses import asdict, dataclass

from pgvector import Vector

from app.config import get_settings
from app.db import get_connection
from app.retrieval import Hit

logger = logging.getLogger("rag.cache")

ALL = "*"  # stored in `collection` when the search covers every collection

# Also in db/schema.sql. Repeated here so an existing database gets the table on first use.
# No vector index: the table is small (a few hundred rows) and a full scan is exact, whereas an
# approximate index combined with the collection and fingerprint filters could miss a match.
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS answer_cache (
    id          BIGSERIAL PRIMARY KEY,
    collection  TEXT        NOT NULL,
    fingerprint TEXT        NOT NULL,
    question    TEXT        NOT NULL,
    embedding   vector(1024) NOT NULL,
    answer      TEXT        NOT NULL,
    refused     BOOLEAN     NOT NULL,
    hits        JSONB       NOT NULL,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    skill       TEXT,
    hit_count   INTEGER     NOT NULL DEFAULT 0,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_hit_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS answer_cache_scope_idx ON answer_cache (collection, fingerprint)
"""

_ready = False


def enabled() -> bool:
    return get_settings().semantic_cache


def _ensure_table(conn) -> None:
    global _ready
    if not _ready:
        conn.execute(CREATE_TABLE)
        _ready = True


def scope(collection: str | None) -> str:
    """The value stored in `collection`: None and "*" both mean every collection."""
    return collection or ALL


def fingerprint(system: str, top_k: int | None, source: str | None, ingested_after=None) -> str:
    """Everything except the question and collection that changes what the answer would be."""
    s = get_settings()
    parts = [
        system,
        top_k if top_k is not None else s.top_k,
        source,
        ingested_after,
        s.llm_provider,
        s.gemini_model if s.llm_provider == "gemini" else s.ollama_model,
        s.retrieval_mode,
        s.refusal_threshold,
        s.candidate_k,
        s.context_budget_tokens,
    ]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:32]


@dataclass
class CachedAnswer:
    answer: str
    refused: bool
    hits: list[Hit]
    prompt_tokens: int
    completion_tokens: int
    skill: str | None
    similarity: float
    question: str  # the stored question that matched


def lookup(vector: list[float], collection: str | None, fp: str) -> CachedAnswer | None:
    """The closest stored question if it is similar enough, else None. Never raises."""
    settings = get_settings()
    try:
        with get_connection() as conn:
            _ensure_table(conn)
            row = conn.execute(
                """
                SELECT id, question, answer, refused, hits, prompt_tokens, completion_tokens, skill,
                       1 - (embedding <=> %s) AS similarity
                FROM answer_cache
                WHERE collection = %s AND fingerprint = %s
                  AND created_at > now() - make_interval(hours => %s)
                ORDER BY embedding <=> %s
                LIMIT 1
                """,
                (Vector(vector), scope(collection), fp, settings.semantic_cache_ttl_hours, Vector(vector)),
            ).fetchone()
            if row is None or row[8] < settings.semantic_cache_threshold:
                return None
            conn.execute(
                "UPDATE answer_cache SET hit_count = hit_count + 1, last_hit_at = now() WHERE id = %s",
                (row[0],),
            )
        return CachedAnswer(
            answer=row[2],
            refused=row[3],
            hits=[Hit(**h) for h in row[4]],
            prompt_tokens=row[5],
            completion_tokens=row[6],
            skill=row[7],
            similarity=float(row[8]),
            question=row[1],
        )
    except Exception:  # noqa: BLE001 - a broken cache must not break answering
        logger.exception("semantic cache lookup failed; answering without it")
        return None


def store(
    question: str,
    vector: list[float],
    collection: str | None,
    fp: str,
    answer: str,
    refused: bool,
    hits: list[Hit],
    prompt_tokens: int,
    completion_tokens: int,
    skill: str | None,
) -> None:
    """Remember an answer. Never raises."""
    settings = get_settings()
    try:
        with get_connection() as conn:
            _ensure_table(conn)
            conn.execute(
                "INSERT INTO answer_cache "
                "(collection, fingerprint, question, embedding, answer, refused, hits, "
                " prompt_tokens, completion_tokens, skill) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)",
                (
                    scope(collection), fp, question, Vector(vector), answer, refused,
                    json.dumps([asdict(h) for h in hits]), prompt_tokens, completion_tokens, skill,
                ),
            )
            # Keep the newest SEMANTIC_CACHE_MAX_ENTRIES rows.
            conn.execute(
                "DELETE FROM answer_cache WHERE id NOT IN "
                "(SELECT id FROM answer_cache ORDER BY created_at DESC, id DESC LIMIT %s)",
                (settings.semantic_cache_max_entries,),
            )
    except Exception:  # noqa: BLE001
        logger.exception("semantic cache store failed")


def invalidate(collection: str) -> int:
    """Forget answers that may rest on the changed collection: its own and every all-collection one.

    Called after a document is added, updated or deleted. Returns the number of rows removed.
    Never raises (the document change has already succeeded).
    """
    try:
        with get_connection() as conn:
            _ensure_table(conn)
            cur = conn.execute(
                "DELETE FROM answer_cache WHERE collection = %s OR collection = %s", (collection, ALL)
            )
            return cur.rowcount
    except Exception:  # noqa: BLE001
        logger.exception("semantic cache invalidation failed")
        return 0


def clear() -> int:
    """Remove every stored answer (for example after changing the prompt rules)."""
    with get_connection() as conn:
        _ensure_table(conn)
        return conn.execute("DELETE FROM answer_cache").rowcount