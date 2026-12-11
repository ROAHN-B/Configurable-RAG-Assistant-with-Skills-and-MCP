"""Widen the best retrieved chunks with their neighbours before they go to the model."""
from dataclasses import replace
from typing import Callable

from app.chunking import estimate_tokens, split_sentences
from app.config import get_settings
from app.retrieval import Hit, fetch_window

REACH = 8  # never look more than this many chunks away from a hit

Fetch = Callable[[int, int, int], list[Hit]]


def _strip_overlap(previous: str, text: str) -> str:
    """The semantic chunker repeats one sentence between neighbours; drop that repeat."""
    sentences = split_sentences(previous)
    if sentences and text.startswith(sentences[-1]):
        return text[len(sentences[-1]):].lstrip()
    return text


def _window(hit: Hit, budget: int, fetch: Fetch) -> list[Hit]:
    """The hit plus neighbours, next chunk first (answers tend to continue forward)."""
    nearby = {c.chunk_index: c for c in fetch(hit.document_id, hit.chunk_index - REACH, hit.chunk_index + REACH)}
    nearby[hit.chunk_index] = hit
    low = high = hit.chunk_index
    tokens = estimate_tokens(hit.content)
    while tokens < budget:
        step_forward = high + 1 in nearby
        if step_forward:
            high += 1
            tokens += estimate_tokens(nearby[high].content)
        if tokens < budget and low - 1 in nearby:
            low -= 1
            tokens += estimate_tokens(nearby[low].content)
        elif not step_forward:
            break
    return [nearby[i] for i in range(low, high + 1)]


def _merge(chunks: list[Hit], originals: list[Hit]) -> Hit:
    """One block from consecutive chunks. Headings that change are written into the text."""
    parts = [chunks[0].content]
    for before, chunk in zip(chunks, chunks[1:]):
        body = _strip_overlap(before.content, chunk.content)
        parts.append(f"## {chunk.heading}\n{body}" if chunk.heading != before.heading else body)
    best = max(originals, key=lambda h: h.relevance)
    return replace(
        chunks[0],
        content="\n\n".join(p for p in parts if p),
        page_end=max(c.page_end if c.page_end is not None else c.page or 0 for c in chunks) or None,
        score=max(h.score for h in originals),
        fused_score=best.fused_score,
        rerank_score=best.rerank_score,
    )


def expand_hits(
    hits: list[Hit], budget: int | None = None, top_n: int | None = None, fetch: Fetch = fetch_window
) -> list[Hit]:
    """Grow the top hits with their neighbours; leave the rest, and the order, as they are."""
    settings = get_settings()
    budget = settings.context_budget_tokens if budget is None else budget
    top_n = settings.context_expand_top if top_n is None else top_n
    if budget <= 0 or top_n <= 0:
        return hits

    # One window per top hit: (document, first index, last index, chunks, hits it came from).
    spans = []
    for rank, hit in enumerate(hits):
        if rank >= top_n or hit.document_id is None or hit.chunk_index is None:
            continue
        chunks = _window(hit, budget, fetch)
        spans.append((hit.document_id, chunks[0].chunk_index, chunks[-1].chunk_index, chunks, [hit]))

    # Merge windows of the same document that overlap or touch, so no text is sent twice.
    spans.sort(key=lambda span: (span[0], span[1]))
    merged: list[tuple] = []
    for span in spans:
        last = merged[-1] if merged else None
        if last and last[0] == span[0] and span[1] <= last[2] + 1:
            by_index = {c.chunk_index: c for c in [*last[3], *span[3]]}
            high = max(last[2], span[2])
            chunks = [by_index[i] for i in range(last[1], high + 1)]
            merged[-1] = (span[0], last[1], high, chunks, [*last[4], *span[4]])
        else:
            merged.append(span)
    spans = merged

    first_rank = {id(h): i for i, h in enumerate(hits)}
    blocks: list[tuple[int, Hit]] = []
    covered: set[tuple[int, int]] = set()
    for doc, low, high, chunks, originals in spans:
        blocks.append((min(first_rank[id(h)] for h in originals), _merge(chunks, originals)))
        covered.update((doc, i) for i in range(low, high + 1))
    for rank, hit in enumerate(hits):
        inside = hit.document_id is not None and (hit.document_id, hit.chunk_index) in covered
        if not inside:
            blocks.append((rank, hit))
    return [hit for _, hit in sorted(blocks, key=lambda pair: pair[0])]