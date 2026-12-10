from eval import run
from app.retrieval import Hit


def hit(source="a.pdf", page=1, score=0.5):
    return Hit(chunk_id=1, collection="c", source=source, page=page, heading=None, content="x", score=score)


def q(match="any", evidence=None, answerable=True, qtype="factual"):
    return {"id": "q", "type": qtype, "question": "?", "answerable": answerable,
            "evidence": evidence if evidence is not None else [{"source": "a.pdf", "pages": [2]}], "match": match}


def test_first_relevant_rank_and_miss():
    hits = [hit(page=1), hit(page=3), hit(page=2)]
    assert run.first_relevant_rank(hits, q()) == 3
    assert run.first_relevant_rank([hit(page=9)], q()) is None


def test_wrong_file_same_page_does_not_match():
    assert run.first_relevant_rank([hit(source="b.pdf", page=2)], q()) is None


def test_any_vs_all_coverage():
    evidence = [{"source": "a.pdf", "pages": [2]}, {"source": "b.pdf", "pages": [1]}]
    hits = [hit("a.pdf", 2), hit("c.pdf", 1)]
    assert run.is_covered(hits, q("any", evidence), 2)
    assert not run.is_covered(hits, q("all", evidence), 2)
    assert run.is_covered(hits + [hit("b.pdf", 1)], q("all", evidence), 3)


def test_recall_respects_k():
    hits = [hit(page=1), hit(page=2)]
    assert not run.is_covered(hits, q(), 1)
    assert run.is_covered(hits, q(), 2)


def test_suggest_threshold_separates_clean_ranges():
    t, acc = run.suggest_threshold([0.6, 0.7], [0.3, 0.4])
    assert 0.4 < t < 0.6 and acc == 1.0


def test_suggest_threshold_reports_overlap():
    _, acc = run.suggest_threshold([0.5, 0.7], [0.4, 0.6])
    assert acc < 1.0


def test_evaluate_summary():
    questions = [q(), q(answerable=False, evidence=[])]
    results = {True: [hit(page=2, score=0.7)], False: [hit(page=9, score=0.3)]}
    calls = iter([results[True], results[False]])
    out = run.evaluate(questions, lambda text: next(calls), ks=(1, 3))
    s = out["summary"]
    assert s["recall@1"] == 1.0 and s["mrr"] == 1.0
    assert s["suggested_threshold"] == 0.5
    assert s["n_unanswerable"] == 1


def test_question_file_is_well_formed():
    questions = run.load_questions(run.DEFAULT_QUESTIONS)
    assert len(questions) == 31
    ids = [x["id"] for x in questions]
    assert len(set(ids)) == len(ids)
    for x in questions:
        assert x["answerable"] == bool(x["evidence"])


def test_top_score_is_the_best_cosine_not_the_first_hit():
    out = run.evaluate([q(answerable=False, evidence=[])], lambda t: [hit(score=0.2), hit(score=0.6)], ks=(1,))
    assert out["rows"][0]["top_score"] == 0.6


def test_page_range_matches_any_page_it_covers():
    spanning = Hit(1, "c", "a.pdf", 10, None, "x", 0.5, page_end=11)
    assert run.hit_matches(spanning, {"source": "a.pdf", "pages": [11]})
    assert not run.hit_matches(spanning, {"source": "a.pdf", "pages": [12]})
    assert not run.hit_matches(Hit(1, "c", "a.pdf", None, None, "x", 0.5), {"source": "a.pdf", "pages": [1]})


def _hit_with(content, source="a.pdf", page=1, page_end=None):
    return Hit(1, "c", source, page, None, content, 0.5, page_end=page_end)


def test_phrase_evidence_judges_the_text_not_the_page():
    evidence = {"source": "a.pdf", "pages": [9], "phrases": ["Trade-off: final image quality"]}
    assert run.hit_matches(_hit_with("... TRADE-OFF:  final\nimage quality depends ...", page=3), evidence)
    assert not run.hit_matches(_hit_with("unrelated text", page=9), evidence)
    assert not run.hit_matches(_hit_with("trade-off: final image quality", source="b.pdf"), evidence)


def test_normalize_folds_quotes_spacing_and_case():
    assert run.normalize("The  model’s\n WEIGHTS") == "the model's weights"


def test_find_missing_phrases_lists_only_absent_ones():
    questions = [{"id": "q1", "evidence": [{"phrases": ["present one", "absent one"]}]}, {"id": "q2", "evidence": []}]
    assert run.find_missing_phrases(questions, lambda p: p.startswith("present")) == ["q1: 'absent one'"]


def test_summary_reports_context_size():
    big = _hit_with("word " * 100)
    out = run.evaluate([q()], lambda t: [big, big], ks=(1,))
    assert out["summary"]["context_tokens@5"] == 2 * 130


def test_every_answerable_question_has_evidence_phrases():
    for x in run.load_questions(run.DEFAULT_QUESTIONS):
        for e in x["evidence"]:
            assert e["phrases"], x["id"]