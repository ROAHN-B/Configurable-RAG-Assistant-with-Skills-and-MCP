"""Thumbs up / thumbs down on answers, stored in Postgres.

One row per request_id: rating the same answer again replaces the earlier rating, so a user who
changes their mind (or toggles a button) never creates duplicates. The question, answer, collection
and skill are stored with the rating so a bad answer can be reviewed without the request's trace.
"""
from app.db import get_connection

RATINGS = {"up": 1, "down": -1}

# Also in db/schema.sql. Repeated here so an existing database (whose init script already ran)
# gets the table the first time feedback is used.
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS feedback (
    id          BIGSERIAL PRIMARY KEY,
    request_id  TEXT        NOT NULL UNIQUE,
    rating      SMALLINT    NOT NULL CHECK (rating IN (-1, 1)),
    comment     TEXT,
    question    TEXT,
    answer      TEXT,
    collection  TEXT,
    skill       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""

_ready = False


def _ensure_table(conn) -> None:
    global _ready
    if not _ready:
        conn.execute(CREATE_TABLE)
        _ready = True


def save_feedback(
    request_id: str,
    rating: str,
    comment: str | None = None,
    question: str | None = None,
    answer: str | None = None,
    collection: str | None = None,
    skill: str | None = None,
) -> int:
    """Store (or replace) the rating for one answer and return the row id."""
    if rating not in RATINGS:
        raise ValueError(f"rating must be one of: {', '.join(RATINGS)}")
    if not request_id.strip():
        raise ValueError("request_id is required")
    with get_connection() as conn:
        _ensure_table(conn)
        row = conn.execute(
            """
            INSERT INTO feedback (request_id, rating, comment, question, answer, collection, skill)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (request_id) DO UPDATE
               SET rating = EXCLUDED.rating, comment = EXCLUDED.comment, question = EXCLUDED.question,
                   answer = EXCLUDED.answer, collection = EXCLUDED.collection, skill = EXCLUDED.skill,
                   updated_at = now()
            RETURNING id
            """,
            (request_id.strip(), RATINGS[rating], comment or None, question, answer, collection, skill),
        ).fetchone()
    return row[0]


def list_feedback(limit: int = 50, rating: str | None = None) -> dict:
    """The newest feedback first, with the totals, for reviewing which answers people disliked."""
    if rating is not None and rating not in RATINGS:
        raise ValueError(f"rating must be one of: {', '.join(RATINGS)}")
    with get_connection() as conn:
        _ensure_table(conn)
        totals = dict(conn.execute("SELECT rating, count(*) FROM feedback GROUP BY rating").fetchall())
        where, params = ("WHERE rating = %s", [RATINGS[rating]]) if rating else ("", [])
        rows = conn.execute(
            f"""
            SELECT id, request_id, rating, comment, question, answer, collection, skill, created_at, updated_at
            FROM feedback {where} ORDER BY updated_at DESC LIMIT %s
            """,
            [*params, limit],
        ).fetchall()
    return {
        "up": int(totals.get(1, 0)),
        "down": int(totals.get(-1, 0)),
        "items": [
            {
                "id": r[0], "request_id": r[1], "rating": "up" if r[2] == 1 else "down", "comment": r[3],
                "question": r[4], "answer": r[5], "collection": r[6], "skill": r[7],
                "created_at": r[8].isoformat(), "updated_at": r[9].isoformat(),
            }
            for r in rows
        ],
    }