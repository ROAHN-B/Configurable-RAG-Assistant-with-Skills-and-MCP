import pytest

from app import generate
from app.config import Settings
from app.retrieval import Hit
from app.rewrite import Rewrite


def hit(source="a.pdf", page=3, score=0.8, content="Employees get 20 days."):
    return Hit(1, "demo", source, page, "Leave", content, score)


def test_labels_with_and_without_page():
    assert generate.source_label(hit()) == "a.pdf, p. 3"
    assert generate.source_label(hit(source="notes.md", page=None)) == "notes.md"


def test_context_lists_labels_headings_and_text():
    ctx = generate.build_context([hit(), hit(source="b.md", page=None, content="Other.")])
    assert "[a.pdf, p. 3] | section: Leave\nEmployees get 20 days." in ctx
    assert "[b.md] | section" in ctx


def test_unverified_citations_are_detected():
    hits = [hit()]
    ok = "Twenty days [a.pdf, p. 3]."
    bad = "Twenty days [a.pdf, p. 3] and ten sick days [hr.pdf, p. 9; a.pdf, p. 3]."
    assert generate.find_unverified_citations(ok, hits) == []
    assert generate.find_unverified_citations(bad, hits) == ["hr.pdf, p. 9"]


def test_multi_page_citation_is_expanded_per_page():
    hits = [hit(page=1), hit(page=2)]
    assert generate.find_unverified_citations("x [a.pdf, p. 1, p. 2]", hits) == []
    # Expanding must not hide a page that was never retrieved.
    assert generate.find_unverified_citations("x [a.pdf, p. 1, p. 9]", hits) == ["a.pdf, p. 9"]


def _settings(monkeypatch, threshold):
    monkeypatch.setattr(
        generate, "get_settings", lambda: Settings(_env_file=None, refusal_threshold=threshold)
    )


def test_no_hits_refuses_without_calling_the_llm(monkeypatch):
    _settings(monkeypatch, None)
    monkeypatch.setattr(generate, "search", lambda *a, **k: [])
    monkeypatch.setattr(generate, "complete", lambda *a, **k: pytest.fail("LLM was called"))
    result = generate.answer_question("anything?")
    assert result.refused and result.text == generate.NOT_FOUND


def test_weak_evidence_refuses_without_calling_the_llm(monkeypatch):
    _settings(monkeypatch, 0.5)
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit(score=0.3)])
    monkeypatch.setattr(generate, "complete", lambda *a, **k: pytest.fail("LLM was called"))
    assert generate.answer_question("anything?").refused


def test_answer_passes_sources_and_history_to_the_llm(monkeypatch):
    _settings(monkeypatch, 0.5)
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit()])
    seen = {}

    def fake_complete(system, messages, **kw):
        seen["system"], seen["messages"] = system, messages
        return "Twenty days [a.pdf, p. 3]."

    monkeypatch.setattr(generate, "complete", fake_complete)
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    result = generate.answer_question("How many leave days?", history=history)

    assert not result.refused and result.unverified_citations == []
    assert seen["messages"][:2] == history
    assert "[a.pdf, p. 3]" in seen["messages"][-1]["content"]
    assert "How many leave days?" in seen["messages"][-1]["content"]
    assert generate.NOT_FOUND in seen["system"]


def test_model_refusal_is_recognised(monkeypatch):
    _settings(monkeypatch, None)
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit()])
    monkeypatch.setattr(generate, "complete", lambda *a, **k: "Not found in the documents.")
    assert generate.answer_question("CEO salary?").refused


def test_gate_uses_the_best_score_not_the_first_hit(monkeypatch):
    _settings(monkeypatch, 0.5)
    # After hybrid fusion the first hit can have a low cosine while a later one is close.
    assert not generate.should_refuse([hit(score=0.3), hit(score=0.7)])
    assert generate.should_refuse([hit(score=0.3), hit(score=0.4)])


def test_label_shows_a_page_range_only_when_the_chunk_spans_pages():
    from dataclasses import replace

    assert generate.source_label(replace(hit(), page=10, page_end=11)).endswith("p. 10-11")
    assert generate.source_label(replace(hit(), page=10, page_end=10)).endswith("p. 10")
    assert generate.source_label(replace(hit(), page=10, page_end=None)).endswith("p. 10")


def test_gate_uses_the_reranker_score_when_present(monkeypatch):
    from dataclasses import replace

    _settings(monkeypatch, 0.5)
    assert generate.should_refuse([replace(hit(score=0.9), rerank_score=0.1)])  # cosine high, reranker low
    assert not generate.should_refuse([replace(hit(score=0.2), rerank_score=0.8)])


def test_model_sees_the_expanded_text_and_citations_check_against_it(monkeypatch):
    from dataclasses import replace

    _settings(monkeypatch, None)
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit()])
    monkeypatch.setattr(
        generate, "expand_hits", lambda hits: [replace(hits[0], page=3, page_end=4, content="WIDER TEXT")]
    )
    seen = {}

    def fake_complete(system, messages, **kw):
        seen["prompt"] = messages[-1]["content"]
        return "Fact [a.pdf, p. 3-4]."

    monkeypatch.setattr(generate, "complete", fake_complete)
    result = generate.answer_question("q")
    assert "WIDER TEXT" in seen["prompt"] and "[a.pdf, p. 3-4]" in seen["prompt"]
    assert result.unverified_citations == [] and result.hits[0].content == "WIDER TEXT"


def test_citation_to_a_page_inside_a_merged_block_is_verified():
    merged = [Hit(1, "c", "a.pdf", 7, "h", "x", 0.9, page_end=8)]
    assert generate.find_unverified_citations("x [a.pdf, p. 8]", merged) == []
    assert generate.find_unverified_citations("x [a.pdf, p. 7–8]", merged) == []
    assert generate.find_unverified_citations("x [a.pdf, p. 9]", merged) == ["a.pdf, p. 9"]
    assert generate.find_unverified_citations("x [b.pdf, p. 8]", merged) == ["b.pdf, p. 8"]

@pytest.mark.parametrize(
    "bracket, expected",
    [
        ("a.pdf, p. 4-8, p. 2", ["a.pdf, p. 4-8", "a.pdf, p. 2"]),
        ("a.pdf, p. 10-12, b.pdf, p. 7-8", ["a.pdf, p. 10-12", "b.pdf, p. 7-8"]),
        ("a.pdf, p. 1\u20133", ["a.pdf, p. 1-3"]),
        ("notes.md", ["notes.md"]),
        ("Source 2", ["Source 2"]),
        ("my, file.pdf, p. 3", ["my, file.pdf, p. 3"]),
    ],
)
def test_bracket_with_several_citations_is_split(bracket, expected):
    assert generate.cited_labels(f"x [{bracket}]") == expected

def test_answer_is_traced_with_steps_tokens_and_outcome(monkeypatch):
    from app import tracing

    _settings(monkeypatch, None)
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit()])
    monkeypatch.setattr(generate, "complete", lambda *a, **k: "Twenty days [a.pdf, p. 3].")
    with tracing.trace("test") as t:
        generate.answer_question("How many days?")
    names = [s.name for s in t.spans]
    assert names == ["test", "answer_question", "rewrite_query","retrieve", "refusal_gate", "expand_context","build_prompt", "generate"]
    request = t.spans[1].attrs
    assert request["refused"] is False and request["prompt_tokens"] > 0 and request["hits"] == 1
    assert t.spans[-1].attrs["completion_tokens"] > 0 and "cost_usd" in t.spans[-1].attrs


def test_refused_answer_stops_after_the_gate(monkeypatch):
    from app import tracing

    _settings(monkeypatch, 0.9)
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit(score=0.1)])
    with tracing.trace("test") as t:
        generate.answer_question("q")
    assert [s.name for s in t.spans][-1] == "refusal_gate" and t.spans[-1].attrs["refused"] is True

def test_cited_indexes_point_at_the_blocks_the_answer_uses():
    hits = [hit(page=3), Hit(2, "demo", "a.pdf", 7, "h", "x", 0.5, page_end=8), hit(source="b.pdf", page=1)]
    assert generate.cited_indexes("A [a.pdf, p. 8] and B [b.pdf, p. 1].", hits) == [1, 2]
    assert generate.cited_indexes("no citations", hits) == []

# ---- skills ----

def _skill(**overrides):
    from pathlib import Path

    from app.skills import Skill

    fields = dict(name="brief", description="d", instructions="Answer in one line.", path=Path("brief/SKILL.md"))
    return Skill(**{**fields, **overrides})


def _capture(monkeypatch):
    seen = {}

    def fake_search(question, **kw):
        seen["search"] = kw
        return [hit()]

    def fake_complete(system, messages, **kw):
        seen["system"] = system
        return "Twenty days [a.pdf, p. 3]."

    _settings(monkeypatch, None)
    monkeypatch.setattr(generate, "search", fake_search)
    monkeypatch.setattr(generate, "expand_hits", lambda hits: hits)
    monkeypatch.setattr(generate, "complete", fake_complete)
    return seen


def test_without_a_skill_nothing_changes(monkeypatch):
    seen = _capture(monkeypatch)
    result = generate.answer_question("q")
    assert seen["system"] == generate.SYSTEM_PROMPT and result.skill is None
    assert seen["search"] == {"collection": None, "top_k": None, "source": None}


def test_a_skill_sets_the_prompt_and_retrieval_defaults(monkeypatch):
    seen = _capture(monkeypatch)
    skill = _skill(collection="handbook", top_k=3, filters={"source": "a.pdf"})
    result = generate.answer_question("q", skill=skill)
    assert seen["system"].startswith(generate.SYSTEM_PROMPT) and "Answer in one line." in seen["system"]
    assert seen["search"] == {"collection": "handbook", "top_k": 3, "source": "a.pdf"}
    assert result.skill == "brief"


def test_what_the_caller_passes_beats_the_skill(monkeypatch):
    seen = _capture(monkeypatch)
    generate.answer_question("q", collection="other", top_k=9, skill=_skill(collection="handbook", top_k=3))
    assert seen["search"]["collection"] == "other" and seen["search"]["top_k"] == 9


def test_a_refusal_still_happens_under_a_skill(monkeypatch):
    _settings(monkeypatch, 0.5)
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit(score=0.1)])
    monkeypatch.setattr(generate, "complete", lambda *a, **k: pytest.fail("LLM was called"))
    result = generate.answer_question("q", skill=_skill())
    assert result.refused and result.skill == "brief"


def test_streaming_uses_the_skill_prompt(monkeypatch):
    seen = _capture(monkeypatch)

    def fake_stream(system, messages, **kw):
        seen["stream_system"] = system
        yield "Twenty days [a.pdf, p. 3]."

    monkeypatch.setattr(generate, "stream_chat", fake_stream)
    events = list(generate.stream_answer("q", skill=_skill()))
    assert "Answer in one line." in seen["stream_system"]
    assert events[-1][1].skill == "brief"


def test_the_skill_name_is_recorded_in_the_trace(monkeypatch):
    from app import tracing

    _capture(monkeypatch)
    with tracing.trace("t") as root:
        generate.answer_question("q", skill=_skill())
    spans = {sp.name: sp.attrs for sp in root.spans}
    assert spans["answer_question"]["skill"] == "brief" and spans["retrieve"]["skill"] == "brief"

def test_number_ranges_in_prose_are_not_mistaken_for_citations():
    text = "Scores on different scales, such as BM25 versus cosine in [-1, 1] [a.pdf, p. 3], or [0, 1]."
    assert generate.cited_labels(text) == ["a.pdf, p. 3"]
    assert generate.find_unverified_citations(text, [hit()]) == []
    # a bracket with words that is not a real source is still reported
    assert generate.find_unverified_citations("x [Source 2]", [hit()]) == ["Source 2"]

def test_star_means_every_collection(monkeypatch):
    seen = _capture(monkeypatch)
    generate.answer_question("q", collection="*", skill=_skill(collection="handbook"))
    assert seen["search"]["collection"] is None


def test_streaming_announces_a_rewritten_query_before_the_sources(monkeypatch):
    _capture(monkeypatch)
    monkeypatch.setattr(generate, "rewrite_question", lambda q, h: Rewrite("full question", True, False, 4, 2, 1.0))
    monkeypatch.setattr(generate, "stream_chat", lambda *a, **k: iter(["Twenty days [a.pdf, p. 3]."]))
    events = list(generate.stream_answer("and then?", history=[]))
    assert [kind for kind, _ in events] == ["rewrite", "sources", "token", "answer"]
    assert events[0][1] == "full question"


def test_streaming_says_nothing_when_the_question_was_not_rewritten(monkeypatch):
    _capture(monkeypatch)
    monkeypatch.setattr(generate, "rewrite_question", lambda q, h: Rewrite(q, False, False, 0, 0, 0.0))
    monkeypatch.setattr(generate, "stream_chat", lambda *a, **k: iter(["Twenty days [a.pdf, p. 3]."]))
    assert [kind for kind, _ in generate.stream_answer("q")] == ["sources", "token", "answer"]

def test_prompt_asks_for_latex_equations_and_keeps_the_refusal_text():
    assert r"\text{H}_2" in generate.SYSTEM_PROMPT  # the example survived the f-string
    assert "{" not in generate.SYSTEM_PROMPT.replace(r"\text{H}", "").replace(r"\text{O}", "").replace(r"\text{}", "")
    assert generate.NOT_FOUND in generate.SYSTEM_PROMPT

def _traced_prepare(monkeypatch, trace_content):
    from app import generate, tracing
    from app.config import Settings
    from app.retrieval import Hit
    from app.rewrite import Rewrite

    hit = Hit(7, "c", "a.pdf", 3, None, "Paris is the capital.", 0.81, fused_score=0.03, rerank_score=0.92)
    emitted = []
    monkeypatch.setattr(tracing, "_emit", emitted.append)
    monkeypatch.setattr(generate, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(tracing, "get_settings", lambda: Settings(_env_file=None, trace_content=trace_content))
    monkeypatch.setattr(generate, "rewrite_question", lambda q, h: Rewrite(q, False))
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit])
    monkeypatch.setattr(generate, "expand_hits", lambda hits: hits)
    with tracing.trace("answer_question"):
        generate.prepare("What is the capital?")
    return {s["name"]: s["attrs"] for s in emitted[0].to_dict()["spans"]}


def test_trace_records_chunks_scores_and_prompt(monkeypatch):
    spans = _traced_prepare(monkeypatch, True)
    assert spans["retrieve"]["chunks"] == [
        {"chunk_id": 7, "source": "a.pdf", "page": 3, "page_end": None, "cosine": 0.81, "rrf": 0.03, "rerank": 0.92}
    ]
    prompt = spans["build_prompt"]
    assert prompt["prompt_tokens"] > 0 and "ONLY the sources" in prompt["system"]
    assert "Paris is the capital." in prompt["messages"][-1]["content"]


def test_trace_hides_the_prompt_text_when_content_is_off(monkeypatch):
    spans = _traced_prepare(monkeypatch, False)
    prompt = spans["build_prompt"]
    assert prompt["system"].startswith("<hidden") and "Paris" not in str(prompt)