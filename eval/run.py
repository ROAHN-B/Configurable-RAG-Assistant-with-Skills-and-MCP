import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

from app.retrieval import Hit

DEFAULT_QUESTIONS = Path(__file__).parent / "questions.jsonl"
KS = (1, 3, 5)


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def hit_matches(hit: Hit, evidence: dict) -> bool:
    return hit.source == evidence["source"] and hit.page in evidence["pages"]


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
            "top_score": hits[0].score if hits else 0.0,
            "latency_ms": latency_ms,
            "retrieved": [f"{h.source} p.{h.page} ({h.score:.3f})" for h in hits],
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
    print(f"  latency:  p50 {s['p50_latency_ms']:.0f} ms, p95 {s['p95_latency_ms']:.0f} ms")
    print(f"\n  recall@{max(ks)} by question type:")
    for t, v in s["by_type"].items():
        print(f"    {t:<12} {v[f'recall@{max(ks)}']:.2f}")
    if "score_ranges" in s:
        r = s["score_ranges"]
        print("\nRefusal gate (top-1 similarity)")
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
    parser.add_argument("--top-k", type=int, default=max(KS), help="Chunks retrieved per question.")
    parser.add_argument("--failures", action="store_true", help="List answerable questions that missed.")
    parser.add_argument("--out", type=Path, help="Write the full results as JSON.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from app.retrieval import search_dense

    questions = load_questions(args.questions)
    result = evaluate(
        questions,
        lambda text: search_dense(text, collection=args.collection, top_k=args.top_k),
        ks=tuple(k for k in KS if k <= args.top_k),
    )
    print_report(result, args.failures, ks=tuple(k for k in KS if k <= args.top_k))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()