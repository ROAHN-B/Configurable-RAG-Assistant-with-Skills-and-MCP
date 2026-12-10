"""Retrieval evaluation: recall@k, MRR and a refusal-threshold analysis. No LLM calls.

Usage:
    python -m eval.run --collection demo --mode hybrid
    python -m eval.run --collection demo --failures --out eval/results/dense.json
"""
import argparse
import json
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Callable

from app.chunking import estimate_tokens
from app.retrieval import SEARCH_MODES, Hit

DEFAULT_QUESTIONS = Path(__file__).parent / "questions.jsonl"
KS = (1, 3, 5, 10, 30)
DEFAULT_TOP_K = 5


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _pages(hit: Hit) -> str:
    return f"{hit.page}-{hit.page_end}" if hit.page_end not in (None, hit.page) else f"{hit.page}"


def normalize(text: str) -> str:
    """Lower-case, fold quotes and compatibility characters, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).lower().strip()


def hit_matches(hit: Hit, evidence: dict) -> bool:
    """A hit is relevant when it comes from the right file and holds the evidence.

    If the evidence lists phrases, the chunk must contain one of them. That judges the text
    itself, so it is fair to small and large chunks alike. Without phrases, the chunk's page
    range must touch an evidence page, which favours chunks that span many pages.
    """
    if hit.source != evidence["source"]:
        return False
    if evidence.get("phrases"):
        content = normalize(hit.content)
        return any(normalize(p) in content for p in evidence["phrases"])
    if hit.page is None:
        return False
    last = hit.page_end if hit.page_end is not None else hit.page
    return any(hit.page <= p <= last for p in evidence["pages"])


def first_relevant_rank(hits: list[Hit], question: dict) -> int | None:
    """1-based rank of the first hit that matches any evidence item (used for MRR)."""
    for rank, hit in enumerate(hits, 1):
        if any(hit_matches(hit, e) for e in question["evidence"]):
            return rank
    return None


def is_covered(hits: list[Hit], question: dict, k: int) -> bool:
    """Recall@k success: 'any' needs one evidence item in the top k, 'all' needs every item."""
    top = hits[:k]
    found = [any(hit_matches(h, e) for h in top) for e in question["evidence"]]
    return all(found) if question["match"] == "all" else any(found)


def find_missing_phrases(questions: list[dict], phrase_exists: Callable[[str], bool]) -> list[str]:
    """Evidence phrases that occur in no chunk at all: usually a typo or a parser difference."""
    return [
        f"{q['id']}: {phrase!r}"
        for q in questions
        for e in q["evidence"]
        for phrase in e.get("phrases", [])
        if not phrase_exists(phrase)
    ]


def suggest_threshold(answerable_tops: list[float], unanswerable_tops: list[float]) -> tuple[float, float]:
    """Pick the refusal threshold that classifies the most questions correctly.

    A question is refused when its best score is below the threshold. Returns (threshold, accuracy).
    """
    scores = sorted(set(answerable_tops + unanswerable_tops))
    candidates = [(a + b) / 2 for a, b in zip(scores, scores[1:])] or [scores[0]]
    total = len(answerable_tops) + len(unanswerable_tops)
    best = (candidates[0], -1.0)
    for t in candidates:
        correct = sum(s >= t for s in answerable_tops) + sum(s < t for s in unanswerable_tops)
        if correct / total > best[1]:
            best = (t, correct / total)
    return best


def evaluate(
    questions: list[dict],
    retrieve: Callable[[str], list[Hit]],
    ks: tuple[int, ...] = KS,
) -> dict:
    rows = []
    for q in questions:
        start = time.perf_counter()
        hits = retrieve(q["question"])
        latency_ms = (time.perf_counter() - start) * 1000
        row = {
            "id": q["id"],
            "type": q["type"],
            "answerable": q["answerable"],
            "top_score": max((h.relevance for h in hits), default=0.0),
            "latency_ms": latency_ms,
            "context_tokens": sum(estimate_tokens(h.content) for h in hits[:5]),
            "retrieved": [f"{h.source} p.{_pages(h)} ({h.score:.3f})" for h in hits],
        }
        if q["answerable"]:
            rank = first_relevant_rank(hits, q)
            row["rank"] = rank
            row["rr"] = 1 / rank if rank else 0.0
            row.update({f"hit@{k}": is_covered(hits, q, k) for k in ks})
        rows.append(row)

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    summary: dict = {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "mrr": statistics.mean(r["rr"] for r in answerable) if answerable else None,
        "context_tokens@5": statistics.mean(r["context_tokens"] for r in rows) if rows else None,
        "p50_latency_ms": statistics.median(r["latency_ms"] for r in rows) if rows else None,
        "p95_latency_ms": (
            sorted(r["latency_ms"] for r in rows)[max(0, round(0.95 * len(rows)) - 1)] if rows else None
        ),
    }
    for k in ks:
        summary[f"recall@{k}"] = statistics.mean(r[f"hit@{k}"] for r in answerable) if answerable else None
    summary["by_type"] = {
        t: {f"recall@{max(ks)}": statistics.mean(r[f"hit@{max(ks)}"] for r in rs)}
        for t in sorted({r["type"] for r in answerable})
        for rs in [[r for r in answerable if r["type"] == t]]
    }
    if answerable and unanswerable:
        a_tops = [r["top_score"] for r in answerable]
        u_tops = [r["top_score"] for r in unanswerable]
        threshold, accuracy = suggest_threshold(a_tops, u_tops)
        summary["score_ranges"] = {
            "answerable_min": min(a_tops),
            "answerable_median": statistics.median(a_tops),
            "unanswerable_max": max(u_tops),
            "unanswerable_median": statistics.median(u_tops),
        }
        summary["suggested_threshold"] = round(threshold, 3)
        summary["gate_accuracy_at_threshold"] = accuracy
    return {"summary": summary, "rows": rows}


def print_report(result: dict, show_failures: bool, ks: tuple[int, ...] = KS) -> None:
    s = result["summary"]
    print(f"\nQuestions: {s['n_answerable']} answerable, {s['n_unanswerable']} unanswerable")
    print("\nRetrieval (answerable questions)")
    for k in ks:
        print(f"  recall@{k}: {s[f'recall@{k}']:.2f}")
    print(f"  MRR:      {s['mrr']:.3f}")
    print(f"  context:  about {s['context_tokens@5']:.0f} tokens in the top 5 chunks")
    print(f"  latency:  p50 {s['p50_latency_ms']:.0f} ms, p95 {s['p95_latency_ms']:.0f} ms")
    print(f"\n  recall@{max(ks)} by question type:")
    for t, v in s["by_type"].items():
        print(f"    {t:<12} {v[f'recall@{max(ks)}']:.2f}")
    if "score_ranges" in s:
        r = s["score_ranges"]
        print("\nRefusal gate (best relevance score: cosine, or reranker score in rerank mode)")
        print(f"  answerable   : min {r['answerable_min']:.3f}, median {r['answerable_median']:.3f}")
        print(f"  unanswerable : max {r['unanswerable_max']:.3f}, median {r['unanswerable_median']:.3f}")
        overlap = r["unanswerable_max"] >= r["answerable_min"]
        print(f"  suggested REFUSAL_THRESHOLD={s['suggested_threshold']} "
              f"(classifies {s['gate_accuracy_at_threshold']:.0%} correctly)")
        if overlap:
            print("  note: the ranges overlap, so no threshold separates them perfectly.")
    if show_failures:
        print("\nMissed at the largest k:")
        for r in result["rows"]:
            if r["answerable"] and not r[f"hit@{max(ks)}"]:
                print(f"  {r['id']}  rank={r['rank']}  {'; '.join(r['retrieved'][:max(ks)])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality on the question set.")
    parser.add_argument("--collection", default="demo")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--mode", choices=sorted(SEARCH_MODES), default="hybrid")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Chunks retrieved per question (use 30 to see candidate recall).")
    parser.add_argument("--failures", action="store_true", help="List answerable questions that missed.")
    parser.add_argument("--out", type=Path, help="Write the full results as JSON.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")


    questions = load_questions(args.questions)
    from app.db import get_connection

    def phrase_exists(phrase: str) -> bool:
        pattern = "%" + normalize(phrase).replace("%", r"\%").replace("_", r"\_") + "%"
        with get_connection() as conn:
            return conn.execute(
                "SELECT 1 FROM chunks WHERE collection = %s "
                "AND regexp_replace(lower(content), '\\s+', ' ', 'g') LIKE %s LIMIT 1",
                (args.collection, pattern),
            ).fetchone() is not None

    missing = find_missing_phrases(questions, phrase_exists)
    if missing:
        print("WARNING: evidence phrases found in no chunk (check the question file or parsing):")
        for m in missing:
            print("  ", m)
    result = evaluate(
        questions,
        lambda text: SEARCH_MODES[args.mode](text, collection=args.collection, top_k=args.top_k),
        ks=tuple(k for k in KS if k <= args.top_k),
    )
    print_report(result, args.failures, ks=tuple(k for k in KS if k <= args.top_k))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()