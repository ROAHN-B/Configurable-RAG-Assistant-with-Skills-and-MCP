import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from app.config import get_settings
from app.parsing import Block

# English text averages about 1.3 tokens per word. This is an estimate, not the embedding
# model's real tokenizer; it is good enough for sizing chunks and cheap to compute.
TOKENS_PER_WORD = 1.3


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int | None
    heading: str | None
    index: int  # position within the document, 0-based
    page_end: int | None = None  # last page the chunk touches; equals page for one-page chunks


def estimate_tokens(text: str) -> int:
    return round(len(text.split()) * TOKENS_PER_WORD)


def chunk_fixed(
    blocks: list[Block], size_tokens: int = 500, overlap_tokens: int = 80
) -> list[Chunk]:
    """Slide a fixed window over the whole document, ignoring headings and table borders.

    Deliberately naive: it is the baseline that structure-aware chunking must beat. A chunk's
    page and heading come from the block its first word belongs to.
    """
    if overlap_tokens >= size_tokens:
        raise ValueError("overlap_tokens must be smaller than size_tokens")

    size_words = max(1, round(size_tokens / TOKENS_PER_WORD))
    step = max(1, size_words - round(overlap_tokens / TOKENS_PER_WORD))

    words: list[tuple[str, int]] = []  # (word, index of the block it came from)
    for i, block in enumerate(blocks):
        words.extend((w, i) for w in block.text.split())

    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        window = words[start : start + size_words]
        origin = blocks[window[0][1]]
        chunks.append(
            Chunk(
                " ".join(w for w, _ in window),
                origin.page,
                origin.heading,
                len(chunks),
                blocks[window[-1][1]].page,
            )
        )
        if start + size_words >= len(words):
            break  # the window reached the end; another step would only repeat the tail
        start += step
    return chunks


# ---------------------------------------------------------------------------------------
# Semantic chunking
# ---------------------------------------------------------------------------------------

Embedder = Callable[[list[str]], list[list[float]]]

# A sentence ends at . ! or ? followed by a space and an upper-case letter, digit or opening
# bracket. Abbreviations such as "e.g., GPT" stay together because a comma follows the dot.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass(frozen=True)
class _Unit:
    text: str
    page: int | None
    heading: str | None


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def _percentile(values: list[float], pct: float) -> float:
    return float(np.percentile(values, pct))


def _split_oversized(text: str, max_tokens: int) -> list[str]:
    """Last resort for one sentence longer than the limit: cut it on word boundaries."""
    max_words = max(1, round(max_tokens / TOKENS_PER_WORD))
    words = text.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def _split_table(block: Block, max_tokens: int) -> list[Chunk]:
    """A table is one chunk. A table over the limit splits between rows, repeating the header row."""
    lines = block.text.splitlines()
    if estimate_tokens(block.text) <= max_tokens or len(lines) < 3:
        return [Chunk(block.text, block.page, block.heading, 0, block.page)]
    header, rows = lines[:2], lines[2:]
    parts: list[list[str]] = [[]]
    for row in rows:
        candidate = "\n".join(header + parts[-1] + [row])
        if parts[-1] and estimate_tokens(candidate) > max_tokens:
            parts.append([])
        parts[-1].append(row)
    return [Chunk("\n".join(header + part), block.page, block.heading, 0, block.page) for part in parts]


def chunk_semantic(
    blocks: list[Block],
    embed: Embedder | None = None,
    min_tokens: int | None = None,
    max_tokens: int | None = None,
    percentile: float | None = None,
) -> list[Chunk]:
    """Split where the meaning shifts, but never across a heading or through a table.

    1. Tables become their own chunks (split between rows only if too large).
    2. Text is split into sentences. A new chunk always starts at a heading change.
    3. Inside a section, consecutive sentences are compared by embedding distance. A boundary
       is placed where the distance is above the given percentile of all distances in the
       document, provided the chunk already has min_tokens.
    4. A chunk is also closed before it would exceed max_tokens.
    5. When a chunk is closed inside a section, its last sentence starts the next one, so a
       fact at the border is findable from both sides.
    """
    settings = get_settings()
    min_tokens = settings.chunk_min_tokens if min_tokens is None else min_tokens
    max_tokens = settings.chunk_max_tokens if max_tokens is None else max_tokens
    percentile = settings.breakpoint_percentile if percentile is None else percentile
    if min_tokens >= max_tokens:
        raise ValueError("min_tokens must be smaller than max_tokens")
    if embed is None:
        from app.embeddings import embed_texts as embed

    # Step 1-2: build runs of sentence units (one run per section) and table chunks, in order.
    items: list[list[_Unit] | Chunk] = []
    for block in blocks:
        if block.kind == "table":
            items.extend(_split_table(block, max_tokens))
            continue
        units = [
            _Unit(piece, block.page, block.heading)
            for sentence in split_sentences(block.text)
            for piece in (
                _split_oversized(sentence, max_tokens)
                if estimate_tokens(sentence) > max_tokens
                else [sentence]
            )
        ]
        if not units:
            continue
        previous = items[-1] if items else None
        if isinstance(previous, list) and previous[-1].heading == block.heading:
            previous.extend(units)  # same section continues
        else:
            items.append(units)

    # Step 3: one embedding call for every sentence, then distances within each run.
    runs = [item for item in items if isinstance(item, list)]
    all_units = [u for run in runs for u in run]
    vectors = np.array(embed([u.text for u in all_units])) if all_units else np.empty((0, 0))
    distances_by_run: list[list[float]] = []
    offset = 0
    for run in runs:
        v = vectors[offset : offset + len(run)]
        distances_by_run.append([float(1 - v[i] @ v[i + 1]) for i in range(len(run) - 1)])
        offset += len(run)
    pooled = [d for ds in distances_by_run for d in ds]
    threshold = _percentile(pooled, percentile) if pooled else float("inf")

    # Step 4-5: walk each run and cut it into chunks.
    chunks: list[Chunk] = []

    def emit(units: list[_Unit]) -> None:
        chunks.append(
            Chunk(" ".join(u.text for u in units), units[0].page, units[0].heading, 0, units[-1].page)
        )

    def carry(units: list[_Unit]) -> list[_Unit]:
        """The overlap sentence, unless it is so long that it would crowd out new text."""
        last = units[-1]
        return [last] if estimate_tokens(last.text) <= max_tokens // 4 else []

    run_no = 0
    for item in items:
        if isinstance(item, Chunk):
            chunks.append(item)
            continue
        units, distances = item, distances_by_run[run_no]
        run_no += 1
        current: list[_Unit] = []
        new_units = 0  # sentences in `current` that are not just the carried-over overlap
        tokens = 0
        for i, unit in enumerate(units):
            size = estimate_tokens(unit.text)
            if new_units and tokens + size > max_tokens:
                emit(current)
                current = carry(current)
                tokens, new_units = sum(estimate_tokens(u.text) for u in current), 0
            current.append(unit)
            tokens += size
            new_units += 1
            if i < len(units) - 1 and distances[i] > threshold and tokens >= min_tokens:
                emit(current)
                current = carry(current)
                tokens, new_units = sum(estimate_tokens(u.text) for u in current), 0
        if new_units:
            emit(current)

    return [Chunk(c.text, c.page, c.heading, n, c.page_end) for n, c in enumerate(chunks)]