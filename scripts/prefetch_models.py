"""Download every model the app uses, so the first question or upload is not slow.

Run while building the Docker image (see Dockerfile) or by hand:  python -m scripts.prefetch_models
The embedding and reranker names come from the same settings the app reads (EMBEDDING_MODEL,
RERANKER_MODEL, RETRIEVAL_MODE).
"""
import sys
from pathlib import Path

from app.config import get_settings

SAMPLE_DIR = Path("corpus/tutorials")


def prefetch_embeddings() -> str:
    from app.embeddings import embed_query

    embed_query("warm up")
    return get_settings().embedding_model


def prefetch_reranker() -> str | None:
    settings = get_settings()
    if settings.retrieval_mode != "rerank":
        return None
    from app import rerank

    rerank._load_model()
    return settings.reranker_model


def prefetch_parser() -> str | None:
    """Docling fetches its layout, table, formula and OCR models the first time it reads a PDF."""
    sample = next(iter(sorted(SAMPLE_DIR.glob("*.pdf"))), None)
    if sample is None:
        return None
    from app.parsing import parse_document

    parse_document(sample)
    return f"docling (read {sample.name})"


def main() -> int:
    steps = [
        ("embedding model", prefetch_embeddings),
        ("reranker", prefetch_reranker),
        ("PDF parser", prefetch_parser),
    ]
    failed = 0
    for label, step in steps:
        try:
            done = step()
            print(f"ok       {label}: {done}" if done else f"skipped  {label}", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep going so one failure does not hide the others
            failed += 1
            print(f"FAILED   {label}: {exc}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())