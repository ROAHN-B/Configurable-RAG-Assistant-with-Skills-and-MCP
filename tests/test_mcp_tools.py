"""The MCP tool handlers, tested as plain functions with the database and the model faked."""
from types import SimpleNamespace

import pytest
from datetime import date

from app import generate, mcp_tools
from app.config import get_settings
from app.generate import Answer
from app.retrieval import Hit
from app.skills import SkillRegistry

COLLECTIONS = [
    {"name": "demo", "documents": 2, "chunks": 40, "last_ingested": None},
    {"name": "legal", "documents": 1, "chunks": 9, "last_ingested": None},
]


def _hit(source="a.pdf", page=3, content="RRF merges rankings.", rerank=0.9, collection="demo"):
    return Hit(chunk_id=1, collection=collection, source=source, page=page, heading="RRF",
               content=content, score=0.5, rerank_score=rerank)


@pytest.fixture(autouse=True)
def fakes(monkeypatch, tmp_path):
    monkeypatch.setattr(mcp_tools, "db_list_collections", lambda: COLLECTIONS)
    skills = tmp_path / "skills"
    (skills / "brief").mkdir(parents=True)
    (skills / "brief" / "SKILL.md").write_text(
        "---\nname: brief\ndescription: Use for short answers.\ncollection: legal\n---\nBe brief.\n", encoding="utf-8")
    (skills / "plain").mkdir()
    (skills / "plain" / "SKILL.md").write_text(
        "---\nname: plain\ndescription: Use for plain answers.\n---\nBe plain.\n", encoding="utf-8")
    registry = SkillRegistry(skills)
    monkeypatch.setattr(mcp_tools, "get_registry", lambda: registry)
    monkeypatch.setenv("DEFAULT_COLLECTION", "demo")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _spy_search(monkeypatch, hits=None):
    calls = []

    def fake(query, collection=None, top_k=None, mode=None, source=None, ingested_after=None):
        calls.append({"query": query, "collection": collection, "top_k": top_k, "source": source,
                      "ingested_after": ingested_after})
        return hits if hits is not None else [_hit()]

    monkeypatch.setattr(mcp_tools, "search", fake)
    return calls


def _spy_answer(monkeypatch, text="RRF merges rankings [a.pdf, p. 3].", refused=False):
    calls = []

    def fake(question, history=None, collection=None, top_k=None, skill=None):
        calls.append({"collection": collection, "top_k": top_k, "skill": skill.name if skill else None})
        return Answer(text, refused=refused, hits=[_hit(), _hit(source="b.pdf", page=1)])

    monkeypatch.setattr(mcp_tools.generate, "answer_question", fake)
    return calls


# ---- search_documents -------------------------------------------------------------------

def test_search_returns_chunks_with_citations(monkeypatch):
    _spy_search(monkeypatch)
    out = mcp_tools.search_documents("what is rrf")
    assert out["count"] == 1
    first = out["results"][0]
    assert first["label"] == "a.pdf, p. 3"
    assert first["content"] == "RRF merges rankings."
    assert first["score"] == 0.9


def test_search_uses_the_default_collection_unless_told(monkeypatch):
    calls = _spy_search(monkeypatch)
    mcp_tools.search_documents("q")
    mcp_tools.search_documents("q", collection="legal")
    mcp_tools.search_documents("q", collection="*")
    assert [c["collection"] for c in calls] == ["demo", "legal", None]


def test_search_passes_top_k_and_the_source_filter(monkeypatch):
    calls = _spy_search(monkeypatch)
    mcp_tools.search_documents("q", top_k=7, filters={"source": " a.pdf "})
    assert calls[0]["top_k"] == 7 and calls[0]["source"] == "a.pdf"


@pytest.mark.parametrize("query", ["", "   ", None])
def test_search_needs_a_query(query):
    with pytest.raises(mcp_tools.ToolError, match="query is required"):
        mcp_tools.search_documents(query)


@pytest.mark.parametrize("top_k", [0, 21, -1, True, 2.5])
def test_search_rejects_a_bad_top_k(top_k):
    with pytest.raises(mcp_tools.ToolError, match="top_k must be"):
        mcp_tools.search_documents("q", top_k=top_k)


def test_search_rejects_unknown_filters_and_collections():
    with pytest.raises(mcp_tools.ToolError, match="Unknown filter.*author.*Supported filters: source"):
        mcp_tools.search_documents("q", filters={"author": "x"})
    with pytest.raises(mcp_tools.ToolError, match="Unknown collection 'nope'.*demo, legal"):
        mcp_tools.search_documents("q", collection="nope")


# ---- ask --------------------------------------------------------------------------------

def test_ask_returns_the_answer_and_only_the_cited_sources(monkeypatch):
    _spy_answer(monkeypatch)
    out = mcp_tools.ask("what is rrf")
    assert out["answer"].startswith("RRF merges")
    assert [c["label"] for c in out["citations"]] == ["a.pdf, p. 3"]  # b.pdf was retrieved, not cited
    assert out["refused"] is False and out["skill"] is None


def test_ask_a_refusal_has_no_citations(monkeypatch):
    _spy_answer(monkeypatch, text=generate.NOT_FOUND, refused=True)
    out = mcp_tools.ask("what is the weather")
    assert out["refused"] is True and out["citations"] == []


def test_ask_collection_precedence(monkeypatch):
    calls = _spy_answer(monkeypatch)
    mcp_tools.ask("q")  # default
    mcp_tools.ask("q", skill="plain")  # skill without a collection: default
    mcp_tools.ask("q", skill="brief")  # the skill's collection: left to the pipeline
    mcp_tools.ask("q", collection="demo", skill="brief")  # the caller wins
    assert [c["collection"] for c in calls] == ["demo", "demo", None, "demo"]


def test_ask_names_the_skill_it_used(monkeypatch):
    calls = _spy_answer(monkeypatch)
    out = mcp_tools.ask("q", skill="Brief")
    assert calls[0]["skill"] == "brief"
    assert out["skill"] == {"name": "brief", "auto": False, "score": None}


def test_ask_rejects_an_unknown_skill_and_lists_the_real_ones(monkeypatch):
    _spy_answer(monkeypatch)
    with pytest.raises(mcp_tools.ToolError, match="Unknown skill 'poetry'.*brief, plain"):
        mcp_tools.ask("q", skill="poetry")


def test_ask_auto_picks_a_skill_or_none(monkeypatch):
    calls = _spy_answer(monkeypatch)
    plain = mcp_tools.get_registry().get("plain")
    monkeypatch.setattr(mcp_tools, "choose_skill", lambda q, skills: SimpleNamespace(skill=plain, score=0.44))
    assert mcp_tools.ask("q", skill="auto")["skill"] == {"name": "plain", "auto": True, "score": 0.44}
    monkeypatch.setattr(mcp_tools, "choose_skill", lambda q, skills: SimpleNamespace(skill=None, score=0.3))
    out = mcp_tools.ask("q", skill="auto")
    assert out["skill"] == {"name": None, "auto": True, "score": 0.3}
    assert calls[-1]["skill"] is None


def test_ask_needs_a_question():
    with pytest.raises(mcp_tools.ToolError, match="question is required"):
        mcp_tools.ask(" ")


def test_an_unavailable_database_gives_a_readable_message(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("Could not connect to the database at localhost:5432/rag. Is it running?")

    monkeypatch.setattr(mcp_tools, "search", boom)
    with pytest.raises(mcp_tools.ToolError, match="database is unavailable"):
        mcp_tools.search_documents("q")


def test_a_model_failure_gives_a_readable_message(monkeypatch):
    def boom(*a, **k):
        raise mcp_tools.LLMError("quota exceeded")

    monkeypatch.setattr(mcp_tools.generate, "answer_question", boom)
    with pytest.raises(mcp_tools.ToolError, match="language model failed: quota exceeded"):
        mcp_tools.ask("q")


# ---- list tools -------------------------------------------------------------------------

def test_list_collections_includes_the_default():
    out = mcp_tools.list_collections()
    assert out["default"] == "demo" and [c["name"] for c in out["collections"]] == ["demo", "legal"]


def test_list_skills_shows_each_skill_and_load_errors():
    out = mcp_tools.list_skills()
    assert [s["name"] for s in out["skills"]] == ["brief", "plain"]
    assert out["errors"] == {}

def test_search_passes_the_date_filter(monkeypatch):
    calls = _spy_search(monkeypatch)
    mcp_tools.search_documents("q", filters={"ingested_after": "2026-12-01"})
    assert calls[0]["ingested_after"] == date(2026, 12, 1)


@pytest.mark.parametrize("value", ["yesterday", "2026-13-01", 20261201])
def test_search_rejects_a_bad_date(value):
    with pytest.raises(mcp_tools.ToolError, match="YYYY-MM-DD"):
        mcp_tools.search_documents("q", filters={"ingested_after": value})