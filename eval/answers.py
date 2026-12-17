"""Answer-level evaluation: run the whole assistant on the question set and score the answers.

Scores per question
  * refusal       : answerable questions must be answered, unanswerable ones refused.
  * correctness   : 0-2 from an LLM judge comparing the answer with the reference answer.
  * faithfulness  : 0/1 from the same judge, whether every claim is supported by the sources.
  * citations     : precision (cited sources that hold the evidence) and recall (evidence cited).
  * cost/latency  : retrieval + generation time, estimated tokens and cost.

The judge is the same model that answers, which tends to be lenient; treat its scores as a
guide and read a sample of the answers in the JSON output.

Usage:
    python -m eval.answers --collection demo-semantic --out eval/results/answers.json
    python -m eval.answers --collection demo-semantic --only q01,q09,q27
"""
import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

from app.config import get_settings
from app.generate import Answer, build_context, cited_labels, hits_for_label, source_label
from app.llm import LLMError, complete
from eval.run import DEFAULT_QUESTIONS, hit_matches, is_covered, load_questions

JUDGE_SYSTEM = """You grade answers written by a retrieval-augmented assistant.
You receive a question, a reference answer written by a person, the sources the assistant was
shown, and the assistant's answer.

Reply with ONLY a JSON object, no other text:
{"correct": 0, "faithful": 1, "reason": "one short sentence"}

correct: 2 = the answer states the key points of the reference answer;
         1 = it states some of them but misses or distorts others;
         0 = it is wrong, off-topic, or says the information is not available.
faithful: 1 = every factual claim in the answer is supported by the sources;
          0 = at least one claim is not in the sources.
Judge meaning, not wording. Source labels in square brackets are citations, not claims."""

Judge = Callable[[str, list[dict]], str]  # (system prompt, messages) -> reply text


def parse_judgement(text: str) -> dict | None:
    """Pull the JSON verdict out of the judge's reply; None if it is missing or malformed."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if data.get("correct") not in (0, 1, 2) or data.get("faithful") not in (0, 1):
        return None
    return {"correct": data["correct"], "faithful": data["faithful"], "reason": str(data.get("reason", ""))}


def grade(question: dict, answer: Answer, judge: Judge = complete) -> dict:
    """Ask the judge to score one answer. Tries twice if the reply is not valid JSON."""
    prompt = (
        f"Question: {question['question']}\n\n"
        f"Reference answer: {question['reference_answer']}\n\n"
        f"Sources shown to the assistant:\n{build_context(answer.hits)}\n\n"
        f"Assistant's answer:\n{answer.text}"
    )
    for _ in range(2):
        verdict = parse_judgement(judge(JUDGE_SYSTEM, [{"role": "user", "content": prompt}]))
        if verdict:
            return verdict
    return {"correct": None, "faithful": None, "reason": "judge reply was not valid JSON"}


def citation_scores(answer: Answer, question: dict) -> dict:
    """Precision: share of cited sources that hold the evidence. Recall: share of evidence cited."""
    labels = cited_labels(answer.text)
    evidence = question["evidence"]

    def holds(label: str, e: dict) -> bool:
        return any(hit_matches(h, e) for h in hits_for_label(label, answer.hits))

    if not labels:
        return {"citation_precision": None, "citation_recall": 0.0, "uncited": True}
    correct = [lab for lab in labels if any(holds(lab, e) for e in evidence)]
    covered = [any(holds(lab, e) for lab in labels) for e in evidence]
    recall = max(covered) if question["match"] == "any" else sum(covered) / len(covered)
    return {
        "citation_precision": len(correct) / len(labels),
        "citation_recall": float(recall),
        "uncited": False,
    }


def evaluate_question(
    question: dict,
    ask: Callable[[str], Answer],
    judge: Judge = complete,
    delay: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    row: dict = {
        "id": question["id"],
        "type": question["type"],
        "answerable": question["answerable"],
        "question": question["question"],
    }
    try:
        answer = ask(question["question"])
    except LLMError as exc:
        return {**row, "error": str(exc)}
    if answer.generation_ms:  # the model was called, so respect its rate limit
        sleep(delay)
    settings = get_settings()
    row.update(
        answer=answer.text,
        refused=answer.refused,
        correct_refusal=answer.refused != question["answerable"],
        unverified_citations=answer.unverified_citations,
        retrieved=[f"{source_label(h)} ({h.relevance:.2f})" for h in answer.hits],
        retrieval_ms=answer.retrieval_ms,
        generation_ms=answer.generation_ms,
        total_ms=answer.retrieval_ms + answer.generation_ms,
        prompt_tokens=answer.prompt_tokens,
        completion_tokens=answer.completion_tokens,
        cost_usd=answer.prompt_tokens / 1e6 * settings.price_input_per_m
        + answer.completion_tokens / 1e6 * settings.price_output_per_m,
    )
    if question["answerable"]:
        # Was the evidence among the chunks the model saw? Separates retrieval failures from
        # generation failures when an answer is wrong or refused.
        row["evidence_retrieved"] = is_covered(answer.hits, question, len(answer.hits))
    if not question["answerable"]:
        row["hallucinated"] = not answer.refused  # answered something it should have refused
        return row
    if answer.refused:
        return {**row, "correct": 0, "faithful": None, "citation_precision": None,
                "citation_recall": 0.0, "uncited": False, "judge_reason": "refused an answerable question"}
    try:
        verdict = grade(question, answer, judge)
    except LLMError as exc:
        return {**row, "error": f"judge failed: {exc}"}
    sleep(delay)
    row.update(correct=verdict["correct"], faithful=verdict["faithful"], judge_reason=verdict["reason"])
    row.update(citation_scores(answer, question))
    return row


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def summarize(rows: list[dict]) -> dict:
    done = [r for r in rows if "error" not in r]
    answerable = [r for r in done if r["answerable"]]
    unanswerable = [r for r in done if not r["answerable"]]
    graded = [r for r in answerable if r.get("correct") is not None]
    answered = [r for r in answerable if not r["refused"]]
    totals = sorted(r["total_ms"] for r in done)
    return {
        "questions": len(rows),
        "errors": len(rows) - len(done),
        "refusal_rate_on_unanswerable": _mean(r["correct_refusal"] for r in unanswerable),
        "false_refusal_rate": _mean(r["refused"] for r in answerable),
        "correctness": _mean(r["correct"] / 2 for r in graded),
        "fully_correct_rate": _mean(r["correct"] == 2 for r in graded),
        "faithfulness": _mean(r.get("faithful") for r in answered if r.get("faithful") is not None),
        "citation_precision": _mean(r.get("citation_precision") for r in answered),
        "citation_recall": _mean(r.get("citation_recall") for r in answered),
        "uncited_answer_rate": _mean(r.get("uncited") for r in answered),
        "evidence_retrieval_rate": _mean(r.get("evidence_retrieved") for r in answerable),
        "answers_with_unverified_citations": _mean(bool(r["unverified_citations"]) for r in done),
        "latency_p50_ms": statistics.median(totals) if totals else None,
        "latency_p95_ms": totals[max(0, round(0.95 * len(totals)) - 1)] if totals else None,
        "prompt_tokens": sum(r["prompt_tokens"] for r in done),
        "completion_tokens": sum(r["completion_tokens"] for r in done),
        "cost_usd": sum(r["cost_usd"] for r in done),
        "correctness_by_type": {
            t: _mean(r["correct"] / 2 for r in graded if r["type"] == t)
            for t in sorted({r["type"] for r in graded})
        },
    }


def _pct(value) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def print_report(summary: dict, rows: list[dict]) -> None:
    s = summary
    print(f"\nQuestions: {s['questions']}  (errors: {s['errors']})")
    print(f"\nEvidence present in the retrieved context: {_pct(s['evidence_retrieval_rate'])}")
    print("\nRefusal")
    print(f"  refused when it should   : {_pct(s['refusal_rate_on_unanswerable'])}")
    print(f"  refused when it should not: {_pct(s['false_refusal_rate'])}")
    print("\nAnswer quality (LLM judge, answerable questions)")
    print(f"  correctness        : {_pct(s['correctness'])}   fully correct: {_pct(s['fully_correct_rate'])}")
    print(f"  faithfulness       : {_pct(s['faithfulness'])}")
    print("\nCitations (answered questions)")
    print(f"  precision          : {_pct(s['citation_precision'])}")
    print(f"  recall             : {_pct(s['citation_recall'])}")
    print(f"  without any citation: {_pct(s['uncited_answer_rate'])}")
    print(f"  naming a source that was not retrieved: {_pct(s['answers_with_unverified_citations'])}")
    print("\nCost and speed")
    if s["latency_p50_ms"] is not None:
        print(f"  latency p50 / p95  : {s['latency_p50_ms'] / 1000:.1f} s / {s['latency_p95_ms'] / 1000:.1f} s")
    print(f"  tokens (estimated) : {s['prompt_tokens']} in, {s['completion_tokens']} out")
    print(f"  cost (estimated)   : ${s['cost_usd']:.4f}")
    print("\n  correctness by type: " + ", ".join(f"{t} {_pct(v)}" for t, v in s["correctness_by_type"].items()))
    problems = [r for r in rows if "error" in r or r.get("correct") in (0, 1) or r.get("hallucinated")]
    if problems:
        print("\nTo review:")
        for r in problems:
            note = r.get("error") or ("answered an unanswerable question" if r.get("hallucinated") else r.get("judge_reason"))
            where = "" if r.get("evidence_retrieved") is None else (
                "  [evidence was in the context]" if r["evidence_retrieved"] else "  [evidence NOT retrieved]")
            print(f"  {r['id']} ({r['type']}): {note}{where}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score full answers on the question set.")
    parser.add_argument("--collection", default="demo")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--only", help="comma-separated question ids, e.g. q01,q27")
    parser.add_argument("--delay", type=float, default=4.5, help="seconds after each LLM call (free tier: 15 per minute)")
    parser.add_argument("--out", type=Path, help="write per-question results as JSON")
    parser.add_argument("--resume", type=Path, help="earlier results JSON: re-run only its failed questions and merge")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from app.generate import answer_question

    questions = load_questions(args.questions)
    previous = {}
    if args.only:
        wanted = set(args.only.split(","))
        questions = [q for q in questions if q["id"] in wanted]
        
    if args.resume:
        saved = json.loads(args.resume.read_text(encoding="utf-8"))
        previous = {r["id"]: r for r in saved["rows"]}
    todo = [q for q in questions if "error" in previous.get(q["id"], {"error": True})]

    settings = get_settings()
    config = {
        "collection": args.collection,
        "retrieval_mode": settings.retrieval_mode,
        "reranker_model": settings.reranker_model if settings.retrieval_mode == "rerank" else None,
        "candidate_k": settings.candidate_k,
        "top_k": settings.top_k,
        "refusal_threshold": settings.refusal_threshold,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.gemini_model if settings.llm_provider == "gemini" else settings.ollama_model,
    }
    print("Configuration:", json.dumps(config))
    fresh = {}
    for n, q in enumerate(todo, 1):
        print(f"[{n}/{len(todo)}] {q['id']}", flush=True)
        fresh[q["id"]] = evaluate_question(q, lambda text: answer_question(text, collection=args.collection), complete, args.delay)
    rows = [fresh.get(q["id"]) or previous[q["id"]] for q in questions]
    summary = summarize(rows)
    print_report(summary, rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": config, "summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()