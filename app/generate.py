import re
from dataclasses import dataclass, field

from app.config import get_settings
from app.llm import Message, complete
from app.retrieval import Hit, search_dense

NOT_FOUND = "Not found in the documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered sources provided in the user's message.

Rules:
1. Use only facts stated in the sources. Never add outside knowledge, even if you know the answer.
2. After every claim, cite the source label in square brackets, exactly as written in the
   source header, for example [handbook.pdf, p. 3]. Use one label per pair of brackets; if a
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


def source_label(hit: Hit) -> str:
    return f"{hit.source}, p. {hit.page}" if hit.page is not None else hit.source


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for h in hits:
        heading = f" | section: {h.heading}" if h.heading else ""
        blocks.append(f"[{source_label(h)}]{heading}\n{h.content}")
    return "\n\n".join(blocks)


_MULTI_PAGE = re.compile(r"^(?P<file>.+?),\s*(?P<pages>p\.\s*\d+(?:\s*,\s*p\.\s*\d+)*)$")

def _expand_citation(citation: str) -> list[str]:
    """Models sometimes write [file, p. 1, p. 2]; treat it as two citations, one per page."""
    match = _MULTI_PAGE.match(citation)
    if not match:
        return [citation]
    return [f"{match['file']}, p. {n}" for n in re.findall(r"\d+", match["pages"])]

def find_unverified_citations(text: str, hits: list[Hit]) -> list[str]:
    """Return cited labels that match no retrieved chunk (possible invention).

    This checks that a cited source was actually retrieved, not that it supports the claim.
    """
    allowed = {source_label(h) for h in hits}
    cited = [
        label
        for group in re.findall(r"\[([^\[\]]+)\]", text)
        for part in group.split(";")
        for label in _expand_citation(part.strip())
    ]
    return sorted({c for c in cited if c not in allowed})


def should_refuse(hits: list[Hit]) -> bool:
    """Retrieval gate: refuse without calling the LLM when evidence is missing or weak."""
    if not hits:
        return True
    threshold = get_settings().refusal_threshold
    return threshold is not None and hits[0].score < threshold


def answer_question(
    question: str,
    history: list[Message] | None = None,
    collection: str | None = None,
    top_k: int | None = None,
) -> Answer:
    hits = search_dense(question, collection=collection, top_k=top_k)
    if should_refuse(hits):
        return Answer(NOT_FOUND, refused=True, hits=hits)

    user_turn = f"Sources:\n\n{build_context(hits)}\n\nQuestion: {question}"
    text = complete(SYSTEM_PROMPT, [*(history or []), {"role": "user", "content": user_turn}]).strip()
    return Answer(
        text=text,
        refused=text.lower().startswith(NOT_FOUND.lower().rstrip(".")),
        hits=hits,
        unverified_citations=find_unverified_citations(text, hits),
    )


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Ask a question and get a cited answer.")
    parser.add_argument("question")
    parser.add_argument("--collection")
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    result = answer_question(args.question, collection=args.collection, top_k=args.top_k)
    print(result.text)
    print(f"\nrefused: {result.refused}")
    if result.unverified_citations:
        print(f"WARNING citations not in retrieved sources: {result.unverified_citations}")
    print("sources retrieved:")
    for h in result.hits:
        print(f"  score={h.score:.3f}  {source_label(h)}  [{h.heading}]")