import os
from functools import lru_cache

from app.config import get_settings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # noisy on Windows, harmless

# Chunks are at most ~700 tokens (see config), so 1024 leaves headroom while keeping
# memory low; the model's own limit is far larger and would only waste RAM on CPU.
MAX_SEQ_LENGTH = 1024


def _check_dimension(actual: int, expected: int) -> None:
    if actual != expected:
        raise RuntimeError(
            f"Embedding model produces {actual}-dim vectors but EMBEDDING_DIM is {expected}. "
            "Update EMBEDDING_DIM and the vector(...) size in db/schema.sql together, "
            "then recreate the database."
        )


@lru_cache
def _load_model():
    # Imported here so tools that never embed do not pay for importing torch.
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    model = SentenceTransformer(settings.embedding_model) # downloads the model
    model.max_seq_length = MAX_SEQ_LENGTH
    _check_dimension(model.get_embedding_dimension(), settings.embedding_dim)
    return model


def embed_texts(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    """Embed passages. Vectors are L2-normalised, so cosine distance in pgvector is exact."""
    if not texts:
        return []
    vectors = _load_model().encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    )
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    # bge-m3 needs no instruction prefix, so queries and passages use the same path.
    return embed_texts([query])[0]


if __name__ == "__main__":
    # First run downloads the model (about 2 GB). Re-running resumes if the download drops.
    import time

    start = time.time()
    a, b, c = embed_texts(
        ["How many days of sick leave do employees get?",
         "Employees are entitled to 10 days of sick leave per year.",
         "The ESP32 supports Wi-Fi and Bluetooth."]
    )
    dot = lambda x, y: sum(p * q for p, q in zip(x, y))
    print(f"dimension: {len(a)}")
    print(f"related pair similarity:   {dot(a, b):.3f}")
    print(f"unrelated pair similarity: {dot(a, c):.3f}")
    print(f"took {time.time() - start:.1f}s")