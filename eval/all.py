"""One command for the whole evaluation: the retrieval ablation and the answer metrics.

    python -m eval.all --collection demo-semantic

It reports recall@k, MRR and retrieval latency for dense, sparse, hybrid and hybrid + rerank, then
correctness, faithfulness, citation accuracy, refusal rate, latency p50/p95 and cost per query for
the configured pipeline. Results are written to eval/results/combined-result/.

The answer part calls the LLM twice per question; --delay keeps it under the free tier's limit.
Use --skip-answers for the retrieval ablation alone (no LLM calls).
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Callable

from eval import answers, run

MODES = (("dense", "Dense only"), ("sparse", "Sparse (BM25) only"), ("hybrid", "Hybrid (RRF)"), ("rerank", "Hybrid + rerank"))
DEFAULT_OUT = Path(__file__).parent / "results" / "combined-result"


def run_ablation(questions: list[dict], search: Callable[[str, str], list], top_k: int) -> dict:
    """Retrieval results per mode. `search(mode, text)` returns the ranked hits."""
    ks = tuple(k for k in run.KS if k <= top_k)
    results = {}
    for mode, _ in MODES:
        search(mode, questions[0]["question"])  # warm-up: model loading must not count as latency
        results[mode] = run.evaluate(questions, lambda text, mode=mode: search(mode, text), ks=ks)["summary"]
    return results


def ablation_table(results: dict) -> str:
    ks = sorted(int(key.split("@")[1]) for key in results["dense"] if key.startswith("recall@"))
    head = ["Setup", *[f"recall@{k}" for k in ks], "MRR", "p50", "p95"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for mode, label in MODES:
        s = results[mode]
        cells = [label, *[f"{s[f'recall@{k}']:.2f}" for k in ks], f"{s['mrr']:.3f}",
                 f"{s['p50_latency_ms']:.0f} ms", f"{s['p95_latency_ms']:.0f} ms"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cost_per_query(summary: dict) -> float | None:
    done = summary["questions"] - summary["errors"]
    return summary["cost_usd"] / done if done else None


def answer_table(summary: dict) -> str:
    def pct(value):
        return "n/a" if value is None else f"{value:.0%}"

    def seconds(ms):
        return "n/a" if ms is None else f"{ms / 1000:.1f} s"

    cost = cost_per_query(summary)
    rows = [
        ("Questions (errors)", f"{summary['questions']} ({summary['errors']})"),
        ("Correctness", pct(summary["correctness"])),
        ("Faithfulness", pct(summary["faithfulness"])),
        ("Citation precision", pct(summary["citation_precision"])),
        ("Citation recall", pct(summary["citation_recall"])),
        ("Refusal rate on unanswerable", pct(summary["refusal_rate_on_unanswerable"])),
        ("False refusal rate", pct(summary["false_refusal_rate"])),
        ("Full answer latency p50 / p95", f"{seconds(summary['latency_p50_ms'])} / {seconds(summary['latency_p95_ms'])}"),
        ("Cost per query (estimated)", "n/a" if cost is None else f"${cost:.5f}"),
    ]
    return "\n".join(["| Metric | Value |", "|---|---|", *[f"| {name} | {value} |" for name, value in rows]])


def run_answers(questions: list[dict], ask: Callable, judge: Callable, delay: float, log=print) -> tuple[dict, list]:
    rows = []
    for n, q in enumerate(questions, 1):
        log(f"  [{n}/{len(questions)}] {q['id']}", flush=True)
        rows.append(answers.evaluate_question(q, ask, judge, delay))
    return answers.summarize(rows), rows


def write_results(out_dir: Path, report: str, data: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the retrieval ablation and the answer evaluation.")
    parser.add_argument("--collection", default="demo-semantic")
    parser.add_argument("--questions", type=Path, default=run.DEFAULT_QUESTIONS)
    parser.add_argument("--top-k", type=int, default=10, help="chunks retrieved per question in the ablation")
    parser.add_argument("--delay", type=float, default=4.5, help="seconds after each LLM call (free tier: 15 per minute)")
    parser.add_argument("--skip-answers", action="store_true", help="retrieval only, no LLM calls")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from app.db import list_collections
    from app.retrieval import SEARCH_MODES

    known = [c["name"] for c in list_collections()]
    if args.collection not in known:
        sys.exit(f"Collection '{args.collection}' is empty or missing. Available: {', '.join(known) or 'none'}.\n"
                 f"Load the sample documents with: python -m app.ingest corpus/tutorials --collection {args.collection}")

    questions = run.load_questions(args.questions)
    print(f"Retrieval ablation: {len(questions)} questions, collection '{args.collection}'")
    ablation = run_ablation(
        questions, lambda mode, text: SEARCH_MODES[mode](text, collection=args.collection, top_k=args.top_k), args.top_k
    )
    report = f"# Evaluation: {args.collection}\n\n## Retrieval ablation\n\n{ablation_table(ablation)}\n"
    print("\n" + ablation_table(ablation))
    data = {"collection": args.collection, "ablation": ablation}

    if not args.skip_answers:
        from app.generate import answer_question
        from app.llm import complete

        print("\nAnswer evaluation (configured pipeline)")
        summary, rows = run_answers(
            questions, lambda text: answer_question(text, collection=args.collection), complete, args.delay
        )
        report += f"\n## Answers\n\n{answer_table(summary)}\n"
        print("\n" + answer_table(summary))
        data.update(answers=summary, rows=rows)

    write_results(args.out_dir, report, data)
    print(f"\nWritten to {args.out_dir / 'report.md'} and results.json")


if __name__ == "__main__":
    main()