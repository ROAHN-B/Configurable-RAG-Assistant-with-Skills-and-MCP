import json

from app.generate import Answer
from app.retrieval import Hit
from eval import all as evaluation

QUESTIONS = [
    {"id": "q1", "type": "factual", "answerable": True, "question": "capital?", "match": "any",
     "reference_answer": "Paris", "evidence": [{"source": "a.pdf", "pages": [1], "phrases": ["Paris"]}]},
    {"id": "q2", "type": "unanswerable", "answerable": False, "question": "world cup?", "match": "any",
     "reference_answer": "", "evidence": []},
]
HIT = Hit(1, "c", "a.pdf", 1, None, "Paris is the capital.", 0.9)


def test_ablation_runs_every_mode_and_tabulates_it():
    calls = []

    def search(mode, text):
        calls.append(mode)
        return [HIT]

    results = evaluation.run_ablation(QUESTIONS, search, top_k=10)
    assert list(results) == ["dense", "sparse", "hybrid", "rerank"]
    assert all(calls.count(mode) == 3 for mode in results)  # one warm-up plus two questions
    table = evaluation.ablation_table(results)
    assert "| Setup | recall@1 | recall@3 | recall@5 | recall@10 | MRR | p50 | p95 |" in table
    assert "| Hybrid + rerank | 1.00 |" in table


def test_answer_metrics_include_cost_per_query():
    def ask(text):
        if text == "capital?":
            return Answer("Paris [a.pdf, p. 1]", False, [HIT], generation_ms=1000, retrieval_ms=500,
                          prompt_tokens=1000, completion_tokens=100)
        return Answer("Not found in the documents.", True, retrieval_ms=100)

    def judge(*args, **kwargs):
        return json.dumps({"correct": 2, "faithful": 1, "reason": "ok"})

    summary, rows = evaluation.run_answers(QUESTIONS, ask, judge, delay=0, log=lambda *a, **k: None)
    assert summary["errors"] == 0 and len(rows) == 2
    assert evaluation.cost_per_query(summary) == summary["cost_usd"] / 2
    table = evaluation.answer_table(summary)
    assert "| Refusal rate on unanswerable | 100% |" in table and "Cost per query" in table


def test_results_are_written(tmp_path):
    evaluation.write_results(tmp_path / "out", "# Evaluation", {"collection": "c"})
    assert (tmp_path / "out" / "report.md").read_text(encoding="utf-8") == "# Evaluation"
    assert json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8")) == {"collection": "c"}