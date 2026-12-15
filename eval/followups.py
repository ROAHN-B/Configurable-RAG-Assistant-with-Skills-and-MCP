"""Does query rewriting help? Retrieval for follow-up questions, with and without it.

Each case in followups.jsonl is a short conversation plus a follow-up that cannot be understood on
its own ("What are its four steps?"). The same retrieval runs twice: once with the question as
typed, once with the rewritten query. Needs the database and the LLM (one call per case).

    python -m eval.followups --collection demo-semantic
"""
import argparse
import json
import sys
from pathlib import Path

from app.retrieval import SEARCH_MODES
from app.rewrite import rewrite_question
from eval.run import first_relevant_rank, is_covered, load_questions

DEFAULT_CASES = Path(__file__).parent / "followups.jsonl"
KS = (1, 3, 5)


def evaluate(cases: list[dict], retrieve, rewrite=rewrite_question) -> dict:
    rows = []
    for case in cases:
        rewritten = rewrite(case["question"], case["history"])
        row = {"id": case["id"], "question": case["question"], "rewritten_query": rewritten.query, "failed": rewritten.failed}
        for name, text in (("raw", case["question"]), ("rewritten", rewritten.query)):
            hits = retrieve(text)
            rank = first_relevant_rank(hits, case)
            row[name] = {"rank": rank, **{f"hit@{k}": is_covered(hits, case, k) for k in KS}}
        rows.append(row)
    summary = {
        name: {
            **{f"recall@{k}": sum(r[name][f"hit@{k}"] for r in rows) / len(rows) for k in KS},
            "mrr": sum(1 / r[name]["rank"] for r in rows if r[name]["rank"]) / len(rows),
        }
        for name in ("raw", "rewritten")
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval for follow-up questions, raw vs rewritten.")
    parser.add_argument("--collection", default="demo")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--mode", choices=sorted(SEARCH_MODES), default=None, help="default: RETRIEVAL_MODE")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from app.config import get_settings

    mode = args.mode or get_settings().retrieval_mode
    result = evaluate(
        load_questions(args.cases),
        lambda text: SEARCH_MODES[mode](text, collection=args.collection, top_k=max(KS)),
    )
    print(f"\nRetrieval for {len(result['rows'])} follow-up questions ({mode})\n")
    print(f"{'':10}" + "".join(f"recall@{k:<4}" for k in KS) + "MRR")
    for name, s in result["summary"].items():
        print(f"{name:10}" + "".join(f"{s[f'recall@{k}']:<10.2f}" for k in KS) + f"{s['mrr']:.3f}")
    print("\nPer question (rank of the first relevant chunk, - = not in the top 5):")
    for r in result["rows"]:
        show = lambda x: x["rank"] if x["rank"] and x["rank"] <= max(KS) else "-"
        note = "  (rewrite failed)" if r["failed"] else ""
        print(f"  {r['id']}  raw {show(r['raw'])}  rewritten {show(r['rewritten'])}{note}\n      {r['question']!r} -> {r['rewritten_query']!r}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()