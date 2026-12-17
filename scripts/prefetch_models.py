"""Download every model the app uses, so the first question or upload is not slow.

Run while building the Docker image (see Dockerfile) or by hand:  python scripts/prefetch_models.py
It reads the same environment variables as the app (EMBEDDING_MODEL, RERANKER_MODEL, RETRIEVAL_MODE)
but imports nothing from app/ on purpose: Docker can then cache this slow step, and editing the
app's code does not make it download 4 GB again.
"""
import os
import sys
from pathlib import Path

SAMPLE_DIR = Path("corpus/tutorials")


def prefetch_embeddings() -> str:
    name = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
    from sentence_transformers import SentenceTransformer

    SentenceTransformer(name)
    return name


def prefetch_reranker() -> str | None:
    if os.environ.get("RETRIEVAL_MODE", "rerank") != "rerank":
        return None
    name = os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-base")
    from sentence_transformers import CrossEncoder

    CrossEncoder(name, max_length=512)
    return name


def prefetch_parser() -> str | None:
    """Docling fetches its layout, table, formula and OCR models the first time it reads a PDF."""
    sample = next(iter(sorted(SAMPLE_DIR.glob("*.pdf"))), None)
    if sample is None:
        return None
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_formula_enrichment = True  # same options as app/parsing.py, so the same models are fetched
    options.ocr_options = RapidOcrOptions(backend="onnxruntime")
    DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}).convert(sample)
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