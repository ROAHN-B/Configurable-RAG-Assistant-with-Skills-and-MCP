import pytest

from app import generate
from app.config import Settings
from app.retrieval import Hit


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
    monkeypatch.setattr(generate, "search_dense", lambda *a, **k: [])
    monkeypatch.setattr(generate, "complete", lambda *a, **k: pytest.fail("LLM was called"))
    result = generate.answer_question("anything?")
    assert result.refused and result.text == generate.NOT_FOUND


def test_weak_evidence_refuses_without_calling_the_llm(monkeypatch):
    _settings(monkeypatch, 0.5)
    monkeypatch.setattr(generate, "search_dense", lambda *a, **k: [hit(score=0.3)])
    monkeypatch.setattr(generate, "complete", lambda *a, **k: pytest.fail("LLM was called"))
    assert generate.answer_question("anything?").refused


def test_answer_passes_sources_and_history_to_the_llm(monkeypatch):
    _settings(monkeypatch, 0.5)
    monkeypatch.setattr(generate, "search_dense", lambda *a, **k: [hit()])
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
    monkeypatch.setattr(generate, "search_dense", lambda *a, **k: [hit()])
    monkeypatch.setattr(generate, "complete", lambda *a, **k: "Not found in the documents.")
    assert generate.answer_question("CEO salary?").refused