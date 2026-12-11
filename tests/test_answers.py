import json

import pytest

from app.generate import Answer, cited_labels
from app.llm import LLMError
from app.retrieval import Hit
from eval import answers

EVIDENCE = [{"source": "a.pdf", "pages": [2], "phrases": ["the key fact"]}]


def hit(source="a.pdf", page=2, content="Here is the key fact."):
    return Hit(1, "c", source, page, "H", content, 0.5)


def question(answerable=True, evidence=EVIDENCE, match="any", qtype="factual"):
    return {"id": "q1", "type": qtype, "question": "?", "answerable": answerable,
            "evidence": evidence if answerable else [], "match": match, "reference_answer": "ref"}


def answer(text="The key fact [a.pdf, p. 2].", refused=False, hits=None, generation_ms=10.0):
    return Answer(text, refused, hits if hits is not None else [hit()], [], 5.0, generation_ms, 100, 20)


def judge_returning(reply):
    return lambda system, messages: reply


GOOD = json.dumps({"correct": 2, "faithful": 1, "reason": "ok"})


# ---- parsing the judge ------------------------------------------------------------------

def test_parse_judgement_accepts_plain_and_fenced_json():
    assert answers.parse_judgement(GOOD)["correct"] == 2
    assert answers.parse_judgement(f"```json\n{GOOD}\n```")["faithful"] == 1


@pytest.mark.parametrize("bad", ["", "no json here", '{"correct": 5, "faithful": 1}', '{"correct": 1}', "{broken"])
def test_parse_judgement_rejects_bad_replies(bad):
    assert answers.parse_judgement(bad) is None


def test_grade_retries_once_then_gives_up():
    replies = iter(["garbage", GOOD])
    assert answers.grade(question(), answer(), lambda s, m: next(replies))["correct"] == 2
    assert answers.grade(question(), answer(), judge_returning("garbage"))["correct"] is None


# ---- citations --------------------------------------------------------------------------

def test_cited_labels_are_expanded_and_deduplicated():
    assert cited_labels("A [a.pdf, p. 1, p. 2] B [a.pdf, p. 1].") == ["a.pdf, p. 1", "a.pdf, p. 2"]


def test_citation_precision_and_recall():
    hits = [hit(page=2), hit(source="b.pdf", page=1, content="unrelated")]
    ans = answer("X [a.pdf, p. 2] Y [b.pdf, p. 1]", hits=hits)
    scores = answers.citation_scores(ans, question())
    assert scores == {"citation_precision": 0.5, "citation_recall": 1.0, "uncited": False}


def test_missing_citation_is_flagged():
    scores = answers.citation_scores(answer("No brackets at all."), question())
    assert scores["uncited"] and scores["citation_recall"] == 0.0


def test_multi_source_recall_needs_every_source():
    evidence = [{"source": "a.pdf", "pages": [2], "phrases": ["the key fact"]},
                {"source": "b.pdf", "pages": [1], "phrases": ["second fact"]}]
    hits = [hit(), hit(source="b.pdf", page=1, content="the second fact")]
    one = answers.citation_scores(answer("X [a.pdf, p. 2]", hits=hits), question(evidence=evidence, match="all"))
    both = answers.citation_scores(answer("X [a.pdf, p. 2] [b.pdf, p. 1]", hits=hits), question(evidence=evidence, match="all"))
    assert one["citation_recall"] == 0.5 and both["citation_recall"] == 1.0


# ---- one question end to end ------------------------------------------------------------

def run(q, ans, judge=judge_returning(GOOD), slept=None):
    return answers.evaluate_question(q, lambda text: ans, judge, delay=1.0, sleep=(slept.append if slept is not None else (lambda s: None)))


def test_correct_answer_is_scored():
    row = run(question(), answer())
    assert row["correct"] == 2 and row["faithful"] == 1 and row["citation_precision"] == 1.0
    assert row["correct_refusal"] is True and row["total_ms"] == 15.0


def test_refusing_an_answerable_question_scores_zero_without_calling_the_judge():
    judge = lambda s, m: pytest.fail("judge should not run")  # noqa: E731
    row = run(question(), answer("Not found in the documents.", refused=True, generation_ms=0.0), judge)
    assert row["correct"] == 0 and row["correct_refusal"] is False


def test_unanswerable_question_refused_or_hallucinated():
    refused = run(question(answerable=False), answer("Not found in the documents.", refused=True))
    assert refused["correct_refusal"] is True and refused["hallucinated"] is False
    invented = run(question(answerable=False), answer("It is 42 [a.pdf, p. 2]."))
    assert invented["correct_refusal"] is False and invented["hallucinated"] is True


def test_llm_errors_are_recorded_not_raised():
    def boom(text):
        raise LLMError("busy")

    row = answers.evaluate_question(question(), boom, judge_returning(GOOD))
    assert row["error"] == "busy"


def test_rate_limit_pause_only_after_real_llm_calls():
    slept = []
    run(question(), answer(), slept=slept)  # answer call + judge call
    assert slept == [1.0, 1.0]
    slept.clear()
    run(question(), answer("Not found in the documents.", refused=True, generation_ms=0.0), slept=slept)
    assert slept == []  # the retrieval gate refused, no model was called


# ---- summary ----------------------------------------------------------------------------

def test_summary_rates():
    rows = [
        run(question(), answer()),
        run(question(), answer("Not found in the documents.", refused=True, generation_ms=0.0)),
        run(question(answerable=False), answer("Not found in the documents.", refused=True)),
        run(question(answerable=False), answer("Invented [a.pdf, p. 2].")),
    ]
    s = answers.summarize(rows)
    assert s["refusal_rate_on_unanswerable"] == 0.5
    assert s["false_refusal_rate"] == 0.5
    assert s["fully_correct_rate"] == 0.5 and s["correctness"] == 0.5
    assert s["prompt_tokens"] == 400 and s["questions"] == 4 and s["errors"] == 0


def test_summary_survives_errors_and_empty_input():
    s = answers.summarize([{"id": "q", "type": "t", "answerable": True, "error": "x"}])
    assert s["errors"] == 1 and s["latency_p50_ms"] is None
    assert answers.summarize([])["questions"] == 0


def test_row_records_what_was_retrieved_and_whether_it_held_the_evidence():
    held = run(question(), answer())
    assert held["evidence_retrieved"] is True and held["retrieved"] == ["a.pdf, p. 2 (0.50)"]
    missed = run(question(), answer(hits=[hit(content="something else")]))
    assert missed["evidence_retrieved"] is False


def test_evidence_retrieval_rate_in_summary():
    rows = [run(question(), answer()), run(question(), answer(hits=[hit(content="nope")]))]
    assert answers.summarize(rows)["evidence_retrieval_rate"] == 0.5

def test_resume_reruns_only_failed_questions(monkeypatch, tmp_path):
    import json
    import sys

    from eval import answers

    ok = {"id": "q1", "type": "factual", "answerable": True, "total_ms": 1.0}
    bad = {"id": "q2", "error": "503"}
    saved = tmp_path / "old.json"
    saved.write_text(json.dumps({"rows": [ok, bad]}), encoding="utf-8")
    questions = [{"id": "q1"}, {"id": "q2"}]
    asked = []
    monkeypatch.setattr(answers, "load_questions", lambda path: questions)
    monkeypatch.setattr(
        answers, "evaluate_question", lambda q, *a, **k: asked.append(q["id"]) or {**ok, "id": q["id"]}
    )
    monkeypatch.setattr(answers, "summarize", lambda rows: {"rows": len(rows)})
    monkeypatch.setattr(answers, "print_report", lambda *a: None)
    out = tmp_path / "new.json"
    monkeypatch.setattr(sys, "argv", ["x", "--resume", str(saved), "--out", str(out)])
    answers.main()
    assert asked == ["q2"]
    assert [r["id"] for r in json.loads(out.read_text(encoding="utf-8"))["rows"]] == ["q1", "q2"]