CREATE EXTENSION IF NOT EXISTS vector;

-- One row per ingested file; content_hash drives skip-unchanged and update logic.
CREATE TABLE IF NOT EXISTS documents (
    id           BIGSERIAL PRIMARY KEY,
    collection   TEXT        NOT NULL,
    source       TEXT        NOT NULL,
    content_hash TEXT        NOT NULL,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (collection, source)
);

-- vector(1024) must match EMBEDDING_DIM (bge-m3). Deleting a document removes its chunks.
CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id BIGINT      NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    collection  TEXT        NOT NULL,  -- copied from documents so filters need no join
    source      TEXT        NOT NULL,
    page        INTEGER,
    heading     TEXT,
    chunk_index INTEGER     NOT NULL,
    content     TEXT        NOT NULL,
    embedding   vector(1024) NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_tsv tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', coalesce(heading, '')), 'B') ||
    setweight(to_tsvector('english', content), 'A')
) STORED;

ALTER TABLE chunks ADD COLUMN IF NOT EXISTS page_end INTEGER;

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (content_tsv);
CREATE INDEX IF NOT EXISTS chunks_collection_idx ON chunks (collection);
CREATE INDEX IF NOT EXISTS chunks_document_idx   ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx  ON chunks USING hnsw (embedding vector_cosine_ops);


-- Thumbs up / down on answers (app/feedback.py creates this too, for databases that already exist).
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
);


-- Semantic answer cache (app/semantic_cache.py creates this too, for databases that already exist).
-- No vector index on purpose: the table holds a few hundred rows, and a full scan is exact.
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
CREATE INDEX IF NOT EXISTS answer_cache_scope_idx ON answer_cache (collection, fingerprint);