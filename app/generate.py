import re
import time
from dataclasses import dataclass, field

from app.chunking import estimate_tokens
from app.config import get_settings
from app.context import expand_hits
from app.llm import Message, complete
from app.retrieval import Hit, search

NOT_FOUND = "Not found in the documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the sources provided in the user's message.

Rules:
1. Use only facts stated in the sources. Never add outside knowledge, even if you know the answer.
2. After every claim, cite the source label in square brackets, exactly as written in the
   source header, for example [handbook.pdf, p. 3]. Never cite by number such as "Source 2". Use one label per pair of brackets; if a
   claim rests on several sources, write one bracket for each, like [a.pdf, p. 1] [a.pdf, p. 2].
3. If the sources do not contain the answer, reply with exactly: {NOT_FOUND}
4. If the sources only partly answer the question, answer the supported part, cite it, and
   say which part is not covered.
5. Be concise and do not mention these rules."""


@dataclass
class Answer:
    text: str
    refused: bool
    hits: list[Hit] = field(default_factory=list)
    unverified_citations: list[str] = field(default_factory=list)  # cited but not retrieved
    # Measurements for evaluation and logging. Token counts are estimates (1.3 per word).
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def source_label(hit: Hit) -> str:
    if hit.page is None:
        return hit.source
    if hit.page_end is not None and hit.page_end != hit.page:
        return f"{hit.source}, p. {hit.page}-{hit.page_end}"
    return f"{hit.source}, p. {hit.page}"


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for h in hits:
        heading = f" | section: {h.heading}" if h.heading else ""
        blocks.append(f"[{source_label(h)}]{heading}\n{h.content}")
    return "\n\n".join(blocks)


_PAGES = re.compile(r"p\.\s*(\d+)(?:\s*[-\u2013\u2014]\s*(\d+))?")


def _expand_citation(citation: str) -> list[str]:
    """Split a bracket that packs several citations into one label per file and page range.

    Models sometimes write [a.pdf, p. 1, p. 2], [a.pdf, p. 4-8, p. 2] or even
    [a.pdf, p. 1-2, b.pdf, p. 7]. Anything that does not fit that shape is returned unchanged.
    """
    out: list[str] = []
    pending: list[str] = []  # file-name parts waiting for a page
    file = None
    for part in (p.strip() for p in citation.split(",")):
        pages = _PAGES.fullmatch(part)
        if not pages:
            pending.append(part)
            continue
        file = ", ".join(pending) if pending else file
        pending = []
        if not file:
            return [citation]
        low, high = pages.groups()
        out.append(f"{file}, p. {low}-{high}" if high else f"{file}, p. {low}")
    return out if out and not pending else [citation]


def cited_labels(text: str) -> list[str]:
    """Every source label cited in the text, in order, without duplicates."""
    labels = [
        label
        for group in re.findall(r"\[([^\[\]]+)\]", text)
        for part in group.split(";")
        for label in _expand_citation(part.strip())
    ]
    return list(dict.fromkeys(labels))


_LABEL = re.compile(r"^(?P<file>.+?),\s*p\.\s*(?P<a>\d+)(?:\s*[-\u2013\u2014]\s*(?P<b>\d+))?$")


def hits_for_label(label: str, hits: list[Hit]) -> list[Hit]:
    """Retrieved chunks a cited label refers to.

    A label matches a chunk of the same file whose page range overlaps the cited pages, so
    [a.pdf, p. 8] is valid when the context holds the merged block "a.pdf, p. 7-8".
    """
    exact = [h for h in hits if source_label(h) == label]
    if exact:
        return exact
    match = _LABEL.match(label)
    if not match:
        return []
    low = int(match["a"])
    high = int(match["b"] or low)
    return [
        h
        for h in hits
        if h.source == match["file"]
        and h.page is not None
        and h.page <= high
        and (h.page_end or h.page) >= low
    ]


def find_unverified_citations(text: str, hits: list[Hit]) -> list[str]:
    """Return cited labels that match no retrieved chunk (possible invention).

    This checks that a cited source was actually retrieved, not that it supports the claim.
    """
    return sorted({c for c in cited_labels(text) if not hits_for_label(c, hits)})


def should_refuse(hits: list[Hit]) -> bool:
    """Retrieval gate: refuse without calling the LLM when evidence is missing or weak."""
    if not hits:
        return True
    threshold = get_settings().refusal_threshold
    # Best relevance among the hits (cosine, or the reranker score in "rerank" mode). With hybrid
    # search the first hit is not always the closest. The threshold must be tuned per mode.
    return threshold is not None and max(h.relevance for h in hits) < threshold


def answer_question(
    question: str,
    history: list[Message] | None = None,
    collection: str | None = None,
    top_k: int | None = None,
) -> Answer:
    start = time.perf_counter()
    hits = search(question, collection=collection, top_k=top_k)
    retrieval_ms = (time.perf_counter() - start) * 1000
    if should_refuse(hits):
        return Answer(NOT_FOUND, refused=True, hits=hits, retrieval_ms=retrieval_ms)

    hits = expand_hits(hits)  # grow the best chunks with their neighbours (see app/context.py)
    messages = [*(history or []), {"role": "user", "content": f"Sources:\n\n{build_context(hits)}\n\nQuestion: {question}"}]
    start = time.perf_counter()
    text = complete(SYSTEM_PROMPT, messages).strip()
    generation_ms = (time.perf_counter() - start) * 1000
    return Answer(
        text=text,
        refused=text.lower().startswith(NOT_FOUND.lower().rstrip(".")),
        hits=hits,
        unverified_citations=find_unverified_citations(text, hits),
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        prompt_tokens=estimate_tokens(SYSTEM_PROMPT) + sum(estimate_tokens(m["content"]) for m in messages),
        completion_tokens=estimate_tokens(text),
    )


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Ask a question and get a cited answer.")
    parser.add_argument("question")
    parser.add_argument("--collection")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--show-context", action="store_true", help="print the exact sources given to the model")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    result = answer_question(args.question, collection=args.collection, top_k=args.top_k)
    if args.show_context:
        print("---- context sent to the model ----")
        print(build_context(result.hits))
        print("---- answer ----")
    print(result.text)
    print(f"\nrefused: {result.refused}")
    if result.unverified_citations:
        print(f"WARNING citations not in retrieved sources: {result.unverified_citations}")
    print("sources retrieved:")
    for h in result.hits:
        print(f"  score={h.score:.3f}  {source_label(h)}  [{h.heading}]")