import re
import time
from datetime import date
from collections.abc import Iterator
from dataclasses import dataclass, field

from app import semantic_cache,tracing
from app.chunking import estimate_tokens
from app.config import get_settings
from app.context import expand_hits
from app.embeddings import embed_query
from app.llm import Message, complete, stream_chat
from app.retrieval import Hit, search
from app.skills import Skill, get_registry
from app.rewrite import Rewrite, rewrite_question

NOT_FOUND = "Not found in the documents."
ALL_COLLECTIONS= "*"
PROMPT_TRACE_LIMIT = 20_000

SYSTEM_PROMPT = rf"""You answer questions using ONLY the sources provided in the user's message.

Rules:
1. Use only facts stated in the sources. Never add outside knowledge, even if you know the answer.
2. After every claim, cite the source label in square brackets, exactly as written in the
   source header, for example [handbook.pdf, p. 3]. Never cite by number such as "Source 2". Use one label per pair of brackets; if a
   claim rests on several sources, write one bracket for each, like [a.pdf, p. 1] [a.pdf, p. 2].
3. If the sources do not contain the answer, reply with exactly: {NOT_FOUND}
4. If the sources only partly answer the question, answer the supported part, cite it, and
   say which part is not covered.
5. Write chemical formulas, equations and mathematical expressions in LaTeX between dollar signs, with
   \text{{}} around element symbols and state symbols, for example
   $2\text{{H}}_2(g) + \text{{O}}_2(g) \rightarrow 2\text{{H}}_2\text{{O}}(l)$, so that they display correctly.
6. Be concise and do not mention these rules."""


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
    skill: str | None = None
    rewritten_query : str | None = None
    cached: bool = False
    cache_similarity: float | None = None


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
        if re.search(r"[A-Za-z]",group)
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


@dataclass
class Prepared:
    hits: list[Hit]
    refused: bool  # the retrieval gate said the evidence is too weak
    messages: list[Message]
    prompt_tokens: int
    retrieval_ms: float
    system : str = SYSTEM_PROMPT
    skill: str | None= None
    rewrite: Rewrite | None= None


def prepare(
    question: str,
    history: list[Message] | None = None,
    collection: str | None = None,
    top_k: int | None = None,
    skill: Skill | None = None,
    ingested_after: date | None = None,
) -> Prepared:
    """Retrieve, apply the refusal gate, expand the context and build the prompt.

    A skill supplies defaults (collection, top_k, source filter) and adds to the system prompt;
    anything the caller passes explicitly wins over the skill.
    """
    settings = get_settings()
    system = skill.system_prompt(SYSTEM_PROMPT) if skill else SYSTEM_PROMPT
    skill_name = skill.name if skill else None
    source = None
    if skill:
        collection = collection or skill.collection
        top_k = top_k or skill.top_k
        source = skill.filters.get("source")
    start = time.perf_counter()
    if collection == ALL_COLLECTIONS:
        collection= None
    with tracing.span("rewrite_query") as step:
        rewrite = rewrite_question(question, history)
        step.set(
            changed=rewrite.changed, failed=rewrite.failed, query=tracing.content(rewrite.query),
            prompt_tokens=rewrite.prompt_tokens, completion_tokens=rewrite.completion_tokens,
        )
    with tracing.span("retrieve", mode=settings.retrieval_mode, skill=skill_name) as step:
        extra = {"ingested_after": ingested_after} if ingested_after else {}
        hits = search(rewrite.query, collection=collection, top_k=top_k, source=source, **extra)
        step.set(hits=len(hits), best_relevance=round(max((h.relevance for h in hits), default=0.0), 3),chunks=tracing.chunk_summaries(hits),)
    retrieval_ms = (time.perf_counter() - start) * 1000
    with tracing.span("refusal_gate", threshold=settings.refusal_threshold) as step:
        refuse = should_refuse(hits)
        step.set(refused=refuse)
    if refuse:
        return Prepared(hits, True, [], 0, retrieval_ms,system,skill_name,rewrite)

    with tracing.span("expand_context") as step:
        before = sum(estimate_tokens(h.content) for h in hits)
        hits = expand_hits(hits)  # grow the best chunks with their neighbours (see app/context.py)
        step.set(blocks=len(hits), tokens_before=before, tokens_after=sum(estimate_tokens(h.content) for h in hits))
    messages = [*(history or []), {"role": "user", "content": f"Sources:\n\n{build_context(hits)}\n\nQuestion: {question}"}]
    prompt_tokens = estimate_tokens(system) + sum(estimate_tokens(m["content"]) for m in messages)
    with tracing.span("build_prompt") as step:
        # The exact text sent to the model. TRACE_CONTENT=false records only the lengths.
        step.set(
            prompt_tokens=prompt_tokens,
            system=tracing.content(system, PROMPT_TRACE_LIMIT),
            messages=[{"role": m["role"], "content": tracing.content(m["content"], PROMPT_TRACE_LIMIT)} for m in messages],
        )
    return Prepared(hits, False, messages, prompt_tokens, retrieval_ms,system,skill_name,rewrite)


def _generation_attrs(prepared: Prepared, text: str) -> dict:
    settings = get_settings()
    completion_tokens = estimate_tokens(text)
    return {
        "completion_tokens": completion_tokens,
        "cost_usd": round(
            prepared.prompt_tokens / 1e6 * settings.price_input_per_m
            + completion_tokens / 1e6 * settings.price_output_per_m,
            6,
        ),
    }

def _rewrite_fields(prepared: Prepared) -> dict:
    """The rewrite is a model call too, so its tokens count towards the answer's usage and cost."""
    rewrite = prepared.rewrite
    return {
        "rewritten_query": rewrite.query if rewrite and rewrite.changed else None,
        "prompt_tokens": rewrite.prompt_tokens if rewrite else 0,
        "completion_tokens": rewrite.completion_tokens if rewrite else 0,
    }
def finish(prepared: Prepared, text: str, generation_ms: float) -> Answer:
    """Turn the model's reply into an Answer: detect a refusal and check the citations."""
    extra = _rewrite_fields(prepared)
    return Answer(
        text=text,
        refused=text.lower().startswith(NOT_FOUND.lower().rstrip(".")),
        hits=prepared.hits,
        unverified_citations=find_unverified_citations(text, prepared.hits),
        retrieval_ms=prepared.retrieval_ms,
        generation_ms=generation_ms,
        prompt_tokens=prepared.prompt_tokens + extra["prompt_tokens"],
        completion_tokens=estimate_tokens(text) + extra["completion_tokens"],
        skill=prepared.skill,
        rewritten_query=extra["rewritten_query"],
    )


def cited_indexes(text: str, hits: list[Hit]) -> list[int]:
    """Positions in `hits` of the context blocks the answer actually cites."""
    matched = [h for label in cited_labels(text) for h in hits_for_label(label, hits)]
    return [i for i, h in enumerate(hits) if any(h is m for m in matched)]


def _refused_answer(prepared: Prepared) -> Answer:
    return Answer(NOT_FOUND, refused=True, hits=prepared.hits, retrieval_ms=prepared.retrieval_ms,skill=prepared.skill, **_rewrite_fields(prepared))

@dataclass
class CacheKey:
    vector: list[float]
    collection: str | None
    fingerprint: str


def _cache_key(
    question: str,
    history: list[Message] | None,
    collection: str | None,
    top_k: int | None,
    skill: Skill | None,
    ingested_after: date | None = None,
) -> CacheKey | None:
    """What identifies this request in the semantic cache, or None when it must not use the cache.

    Only first-turn questions are cached: a follow-up means something different after different
    history. The collection, top_k and source filter are resolved the same way `prepare` does.
    """
    if history or not semantic_cache.enabled():
        return None
    system = skill.system_prompt(SYSTEM_PROMPT) if skill else SYSTEM_PROMPT
    source = None
    if skill:
        collection = collection or skill.collection
        top_k = top_k or skill.top_k
        source = skill.filters.get("source")
    if collection == ALL_COLLECTIONS:
        collection = None
    try:
        vector = embed_query(question)
    except Exception:  # noqa: BLE001 - never let the cache stop a question being answered
        return None
    extra = {"ingested_after": ingested_after} if ingested_after else {}
    return CacheKey(vector, collection, semantic_cache.fingerprint(system, top_k, source, **extra))


def _cache_lookup(key: CacheKey | None, question: str, skill: Skill | None) -> Answer | None:
    """An Answer rebuilt from the cache, or None on a miss (or when the cache is not used)."""
    if key is None:
        return None
    start = time.perf_counter()
    with tracing.span("semantic_cache") as step:
        found = semantic_cache.lookup(key.vector, key.collection, key.fingerprint)
        step.set(hit=found is not None)
        if found is None:
            return None
        step.set(similarity=round(found.similarity, 4), matched_question=tracing.content(found.question))
    return Answer(
        text=found.answer,
        refused=found.refused,
        hits=found.hits,
        retrieval_ms=(time.perf_counter() - start) * 1000,  # the lookup; nothing else ran
        skill=skill.name if skill else None,
        cached=True,
        cache_similarity=round(found.similarity, 4),
    )


def _cache_store(key: CacheKey | None, question: str, result: Answer) -> None:
    """Remember a fresh answer. Answers whose citations could not be verified are not kept."""
    if key is None or result.cached or result.unverified_citations:
        return
    semantic_cache.store(
        question, key.vector, key.collection, key.fingerprint, result.text, result.refused,
        result.hits, result.prompt_tokens, result.completion_tokens, result.skill,
    )

def answer_question(
    question: str,
    history: list[Message] | None = None,
    collection: str | None = None,
    top_k: int | None = None,
    skill: Skill | None = None,
    ingested_after: date | None = None,
) -> Answer:
    with tracing.trace(
        "answer_question", 
        collection=collection, 
        question=tracing.content(question), 
        history_turns=len(history or []),
        skill=skill.name if skill else None,
    ) as request:
        key = _cache_key(question, history, collection, top_k, skill, ingested_after)
        result = _cache_lookup(key, question, skill)
        if result is None:
            prepared = prepare(question, history, collection, top_k, skill, ingested_after)
            if prepared.refused:
                result = _refused_answer(prepared)
            else:
                start = time.perf_counter()
                with tracing.span("generate", provider=get_settings().llm_provider, prompt_tokens=prepared.prompt_tokens) as step:
                    text = complete(prepared.system, prepared.messages).strip()
                    step.set(**_generation_attrs(prepared, text))
                result = finish(prepared, text, (time.perf_counter() - start) * 1000)
            _cache_store(key, question, result)
        request.set(
            cached=result.cached,
            refused=result.refused,
            hits=len(result.hits),
            unverified_citations=len(result.unverified_citations),
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            answer=tracing.content(result.text),
        )
        return result


def stream_answer(
    question: str,
    history: list[Message] | None = None,
    collection: str | None = None,
    top_k: int | None = None,
    skill:Skill | None = None,
    ingested_after: date | None = None,
) -> Iterator[tuple[str, object]]:
    """Like answer_question, but yields as it goes, for a chat UI.

    Yields ("rewrite", query) first, only when a follow-up was rewritten for the search, then ("sources", hits) once retrieval is done, then ("token", text) for each piece the
    model writes, then ("answer", Answer). A refused question yields no sources and the
    refusal text as one token. Run it to the end inside one thread: spans use a context variable.
    """
    key = _cache_key(question, history, collection, top_k, skill, ingested_after)
    cached = _cache_lookup(key, question, skill)
    if cached is not None:
        yield "sources", [] if cached.refused else cached.hits
        yield "token", cached.text
        yield "answer", cached
        return
    prepared = prepare(question, history, collection, top_k, skill, ingested_after)
    if prepared.rewrite and prepared.rewrite.changed:
        yield "rewrite", prepared.rewrite.query
    if prepared.refused :
        yield "sources", []
        yield "token", NOT_FOUND
        refused = _refused_answer(prepared)
        _cache_store(key,question,refused)
        yield "answer", refused
        return
    yield "sources", prepared.hits
    pieces: list[str] = []
    start = time.perf_counter()
    with tracing.span("generate", provider=get_settings().llm_provider, prompt_tokens=prepared.prompt_tokens) as step:
        for piece in stream_chat(prepared.system, prepared.messages):
            pieces.append(piece)
            yield "token", piece
        text = "".join(pieces).strip()
        step.set(**_generation_attrs(prepared, text))
    final = finish(prepared, text, (time.perf_counter() - start) * 1000)
    _cache_store(key, question, final)
    yield "answer", final

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Ask a question and get a cited answer.")
    parser.add_argument("question")
    parser.add_argument("--collection")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--skill", help="answer with this skill (see python -m app.skills)")
    parser.add_argument("--show-context", action="store_true", help="print the exact sources given to the model")
    parser.add_argument("--trace", action="store_true", help="print where the time went")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    chosen = None
    if args.skill:
        chosen = get_registry().get(args.skill)
        if not chosen:
            names = ", ".join(sk.name for sk in get_registry().skills()) or "none"
            sys.exit(f"No skill named '{args.skill}'. Available: {names}")

    with tracing.trace("cli") as request:
        result = answer_question(args.question, collection=args.collection, top_k=args.top_k, skill=chosen)

    if args.show_context:
        print("---- context sent to the model ----")
        print(build_context(result.hits))
        print("---- answer ----")
    print(result.text)
    print(f"\nrefused: {result.refused}" + (f"   skill: {result.skill}" if result.skill else ""))
    if result.unverified_citations:
        print(f"WARNING citations not in retrieved sources: {result.unverified_citations}")
    print("sources retrieved:")
    for h in result.hits:
        print(f"  score={h.score:.3f}  {source_label(h)}  [{h.heading}]")
    if args.trace:
        print("\n" + tracing.format_trace(request))