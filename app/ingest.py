
import argparse
import hashlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pgvector import Vector
from app import semantic_cache
from app.chunking import Chunk, chunk_fixed, chunk_semantic
from app.db import close_pool, get_connection
from app.embeddings import embed_texts
from app.parsing import SUPPORTED_SUFFIXES, Block, parse_document

Chunker = Callable[[list[Block]], list[Chunk]]
Progress = Callable[[str,float],None]
EMBED_BATCH = 32
CHUNKERS: dict[str, Chunker] = {"fixed": chunk_fixed, "semantic": chunk_semantic}


@dataclass(frozen=True)
class IngestResult:
    source: str
    status: str  # "added", "updated" or "skipped"
    chunks: int = 0


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def ingest_file(
    path: str | Path,
    collection: str = "default",
    chunker: Chunker = chunk_fixed,
    force: bool = False,
    progress: Progress | None = None,
) -> IngestResult:
    """Add or refresh one file. A document is identified by (collection, file name).

    `progress(stage, fraction)` is called as the work moves through reading, parsing, chunking,
    embedding and saving (used by the upload endpoint to show a progress bar).
    """
    report = progress or (lambda stage, fraction: None)
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file type '{path.suffix}' for {path.name}. "
            f"Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )
    report("reading",0)
    source, digest = path.name, file_hash(path)

    with get_connection() as conn:
        existing = conn.execute(
            "SELECT id, content_hash FROM documents WHERE collection = %s AND source = %s",
            (collection, source),
        ).fetchone()
    if existing and existing[1] == digest and not force:
        return IngestResult(source, "skipped")

    # Parsing and embedding are slow, so they run before we open the write transaction.
    report("parsing", 0)
    blocks = parse_document(path)
    report("chunking", 0)
    chunks = chunker(blocks)
    if not chunks:
        raise ValueError(f"No extractable text found in {source}")
    texts = [c.text for c in chunks]
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        report("embedding", start / len(texts))
        vectors.extend(embed_texts(texts[start:start + EMBED_BATCH]))
    report("saving", 0)

    with get_connection() as conn:  # one transaction: a failure leaves the old version intact
        if existing:
            doc_id = existing[0]
            conn.execute(
                "UPDATE documents SET content_hash = %s, ingested_at = now() WHERE id = %s",
                (digest, doc_id),
            )
            conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
        else:
            doc_id = conn.execute(
                "INSERT INTO documents (collection, source, content_hash) "
                "VALUES (%s, %s, %s) RETURNING id",
                (collection, source, digest),
            ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks "
                "(document_id, collection, source, page, page_end, heading, chunk_index, content, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (doc_id, collection, source, c.page, c.page_end, c.heading, c.index, c.text, Vector(v))
                    for c, v in zip(chunks, vectors)
                ],
            )
    semantic_cache.invalidate(collection)
    return IngestResult(source, "updated" if existing else "added", len(chunks))


def delete_document(source: str, collection: str = "default") -> bool:
    """Remove a document and (through ON DELETE CASCADE) all of its chunks."""
    with get_connection() as conn:
        cur = conn.execute(
            "DELETE FROM documents WHERE collection = %s AND source = %s", (collection, source)
        )
        removed = cur.rowcount > 0
    if removed:
        semantic_cache.invalidate(collection)
    return removed


def collect_files(path: str | Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(
            p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
        )
    raise FileNotFoundError(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest documents into a collection.")
    parser.add_argument("path", nargs="?", help="a file, or a folder to scan recursively")
    parser.add_argument("--collection", default="default")
    parser.add_argument(
        "--chunker", choices=sorted(CHUNKERS), default="semantic",
        help="chunking strategy (default: semantic). An unchanged file is skipped unless you "
             "pass --force, or ingest into a new --collection to keep both versions.",
    )
    parser.add_argument(
        "--force", action="store_true", help="re-ingest even if the file is unchanged"
    )
    parser.add_argument("--delete", metavar="FILE_NAME", help="remove a document by file name")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        if args.delete:
            removed = delete_document(args.delete, args.collection)
            print("deleted" if removed else "not found", args.delete)
            return 0 if removed else 1
        if not args.path:
            parser.error("give a PATH to ingest, or --delete FILE_NAME")

        failed = 0
        for file in collect_files(args.path):
            try:
                r = ingest_file(file, args.collection, CHUNKERS[args.chunker], args.force)
                print(f"{r.status:<8} {r.source}" + (f" ({r.chunks} chunks)" if r.chunks else ""))
            except Exception as exc:  # keep going so one bad file does not stop the batch
                failed += 1
                print(f"failed   {file.name}: {exc}")
        return 1 if failed else 0
    finally:
        close_pool()


if __name__ == "__main__":
    sys.exit(main())