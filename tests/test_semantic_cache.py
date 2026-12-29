import pytest

from app import generate, ingest, semantic_cache
from app.config import Settings
from app.db import check_database, close_pool, get_connection
from app.retrieval import Hit
from app.semantic_cache import CachedAnswer
from app.skills import Skill

COLLECTION = "pytest-cache"  # the database tests only ever touch this collection
DIM = 1024


def hit(content="Employees get 20 days."):
    return Hit(1, "demo", "a.pdf", 3, "Leave", content, 0.8)


def vec(*head):
    """A 1024-dim vector that starts with `head` and is zero after it."""
    return [*head] + [0.0] * (DIM - len(head))


def cached(refused=False, text="Twenty days [a.pdf, p. 3]."):
    return CachedAnswer(
        answer=text, refused=refused, hits=[hit()], prompt_tokens=900, completion_tokens=20,
        skill=None, similarity=0.97, question="How many leave days?",
    )


# ---- no database needed -------------------------------------------------------------

def _settings(monkeypatch, **overrides):
    s = Settings(_env_file=None, **overrides)
    monkeypatch.setattr(semantic_cache, "get_settings", lambda: s)
    return s


def test_the_cache_is_off_by_default():
    assert Settings(_env_file=None).semantic_cache is False


def test_threshold_and_limits_are_validated():
    with pytest.raises(ValueError, match="SEMANTIC_CACHE_THRESHOLD"):
        Settings(_env_file=None, semantic_cache_threshold=0.1)
    with pytest.raises(ValueError, match="SEMANTIC_CACHE_TTL_HOURS"):
        Settings(_env_file=None, semantic_cache_ttl_hours=0)


def test_scope_treats_none_and_star_as_all_collections():
    assert semantic_cache.scope(None) == semantic_cache.scope("*") == "*"
    assert semantic_cache.scope("demo") == "demo"


def test_fingerprint_is_stable_and_changes_with_what_shapes_the_answer(monkeypatch):
    _settings(monkeypatch)
    base = semantic_cache.fingerprint("rules", 5, None)
    assert base == semantic_cache.fingerprint("rules", 5, None)
    assert base != semantic_cache.fingerprint("rules, edited skill", 5, None)  # skill text changed
    assert base != semantic_cache.fingerprint("rules", 8, None)                # different top_k
    assert base != semantic_cache.fingerprint("rules", 5, "handbook.pdf")      # different source filter
    assert semantic_cache.fingerprint("rules", None, None) == semantic_cache.fingerprint("rules", 5, None)  # default top_k


def test_fingerprint_changes_with_the_model_and_the_retrieval_settings(monkeypatch):
    _settings(monkeypatch, retrieval_mode="rerank")
    rerank = semantic_cache.fingerprint("rules", 5, None)
    _settings(monkeypatch, retrieval_mode="dense")
    assert semantic_cache.fingerprint("rules", 5, None) != rerank
    _settings(monkeypatch, retrieval_mode="rerank", gemini_model="another-model")
    assert semantic_cache.fingerprint("rules", 5, None) != rerank
    _settings(monkeypatch, retrieval_mode="rerank", refusal_threshold=0.5)
    assert semantic_cache.fingerprint("rules", 5, None) != rerank


@pytest.fixture
def on(monkeypatch):
    """The cache switched on, with the embedding, lookup and store replaced by recorders."""
    log = {"stored": [], "lookups": 0}
    monkeypatch.setattr(semantic_cache, "enabled", lambda: True)
    monkeypatch.setattr(generate, "embed_query", lambda q: vec(1.0))
    monkeypatch.setattr(semantic_cache, "fingerprint", lambda *a: "fp")
    monkeypatch.setattr(generate, "get_settings", lambda: Settings(_env_file=None, refusal_threshold=None))

    def fake_store(*args):
        log["stored"].append(args)

    monkeypatch.setattr(semantic_cache, "store", fake_store)
    log["found"] = None

    def fake_lookup(*args):
        log["lookups"] += 1
        return log["found"]

    monkeypatch.setattr(semantic_cache, "lookup", fake_lookup)
    return log


def _llm(monkeypatch, text="Twenty days [a.pdf, p. 3]."):
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit()])
    monkeypatch.setattr(generate, "complete", lambda *a, **k: text)


def test_off_means_no_embedding_no_lookup_no_store(monkeypatch):
    monkeypatch.setattr(semantic_cache, "enabled", lambda: False)
    monkeypatch.setattr(generate, "embed_query", lambda q: pytest.fail("embedded"))
    monkeypatch.setattr(semantic_cache, "lookup", lambda *a: pytest.fail("looked up"))
    monkeypatch.setattr(semantic_cache, "store", lambda *a: pytest.fail("stored"))
    monkeypatch.setattr(generate, "get_settings", lambda: Settings(_env_file=None, refusal_threshold=None))
    _llm(monkeypatch)
    result = generate.answer_question("How many leave days?")
    assert not result.cached and result.text.startswith("Twenty days")


def test_a_hit_skips_retrieval_and_the_llm(monkeypatch, on):
    on["found"] = cached()
    monkeypatch.setattr(generate, "search", lambda *a, **k: pytest.fail("searched"))
    monkeypatch.setattr(generate, "complete", lambda *a, **k: pytest.fail("LLM was called"))
    result = generate.answer_question("How many days of leave do I get?")
    assert result.cached and result.cache_similarity == 0.97
    assert result.text == "Twenty days [a.pdf, p. 3]." and not result.refused
    assert result.hits == [hit()]
    assert result.generation_ms == 0 and result.prompt_tokens == 0 and result.completion_tokens == 0
    assert on["stored"] == []  # a cached answer is not stored again


def test_a_cached_refusal_is_returned_as_a_refusal(monkeypatch, on):
    on["found"] = cached(refused=True, text=generate.NOT_FOUND)
    monkeypatch.setattr(generate, "search", lambda *a, **k: pytest.fail("searched"))
    result = generate.answer_question("What is the CEO's salary?")
    assert result.cached and result.refused and result.text == generate.NOT_FOUND


def test_a_miss_runs_the_pipeline_and_stores_the_answer(monkeypatch, on):
    _llm(monkeypatch)
    result = generate.answer_question("How many leave days?", collection="demo")
    assert not result.cached
    assert len(on["stored"]) == 1
    question, vector, collection, fp, text, refused, hits, *_ = on["stored"][0]
    assert (question, collection, fp, refused) == ("How many leave days?", "demo", "fp", False)
    assert text.startswith("Twenty days") and hits == [hit()] and vector[0] == 1.0


def test_all_collections_is_stored_as_none(monkeypatch, on):
    _llm(monkeypatch)
    generate.answer_question("How many leave days?", collection="*")
    assert on["stored"][0][2] is None


def test_a_refusal_from_the_gate_is_stored_too(monkeypatch, on):
    monkeypatch.setattr(generate, "search", lambda *a, **k: [])
    monkeypatch.setattr(generate, "complete", lambda *a, **k: pytest.fail("LLM was called"))
    result = generate.answer_question("Unrelated question?")
    assert result.refused and on["stored"][0][5] is True


def test_follow_ups_never_use_the_cache(monkeypatch, on):
    _llm(monkeypatch)
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    generate.answer_question("and the cost?", history=history)
    assert on["lookups"] == 0 and on["stored"] == []


def test_an_answer_with_an_invented_citation_is_not_stored(monkeypatch, on):
    _llm(monkeypatch, text="Twenty days [made-up.pdf, p. 9].")
    result = generate.answer_question("How many leave days?")
    assert result.unverified_citations == ["made-up.pdf, p. 9"]
    assert on["stored"] == []


def test_a_failing_embedding_falls_back_to_a_normal_answer(monkeypatch, on):
    def boom(q):
        raise RuntimeError("model not loaded")

    monkeypatch.setattr(generate, "embed_query", boom)
    _llm(monkeypatch)
    result = generate.answer_question("How many leave days?")
    assert not result.cached and result.text.startswith("Twenty days")
    assert on["lookups"] == 0 and on["stored"] == []


def test_a_skill_edit_gives_a_new_fingerprint_input(monkeypatch, on, tmp_path):
    seen = []
    monkeypatch.setattr(semantic_cache, "fingerprint", lambda system, top_k, source: seen.append((system, top_k, source)) or "fp")
    _llm(monkeypatch)
    skill = Skill("brief", "d", "Answer in one line.", tmp_path / "SKILL.md", top_k=3, filters={"source": "a.pdf"})
    generate.answer_question("How many leave days?", skill=skill)
    system, top_k, source = seen[0]
    assert "Answer in one line." in system and top_k == 3 and source == "a.pdf"


def test_the_skills_collection_is_the_cache_scope(monkeypatch, on, tmp_path):
    _llm(monkeypatch)
    skill = Skill("hr", "d", "x", tmp_path / "SKILL.md", collection="policies")
    generate.answer_question("How many leave days?", skill=skill)
    assert on["stored"][0][2] == "policies"


def _events(**kwargs):
    return list(generate.stream_answer("How many leave days?", **kwargs))


def test_stream_hit_sends_sources_then_the_text_then_the_answer(monkeypatch, on):
    on["found"] = cached()
    monkeypatch.setattr(generate, "search", lambda *a, **k: pytest.fail("searched"))
    monkeypatch.setattr(generate, "stream_chat", lambda *a, **k: pytest.fail("LLM was called"))
    events = _events()
    assert [kind for kind, _ in events] == ["sources", "token", "answer"]
    assert events[0][1] == [hit()] and events[1][1] == "Twenty days [a.pdf, p. 3]."
    assert events[2][1].cached


def test_stream_hit_for_a_refusal_has_no_sources(monkeypatch, on):
    on["found"] = cached(refused=True, text=generate.NOT_FOUND)
    events = _events()
    assert events[0] == ("sources", []) and events[1] == ("token", generate.NOT_FOUND)


def test_stream_miss_stores_the_finished_answer(monkeypatch, on):
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit()])
    monkeypatch.setattr(generate, "stream_chat", lambda *a, **k: iter(["Twenty days ", "[a.pdf, p. 3]."]))
    events = _events()
    assert events[-1][0] == "answer" and not events[-1][1].cached
    assert len(on["stored"]) == 1 and on["stored"][0][4] == "Twenty days [a.pdf, p. 3]."


def test_stream_follow_up_skips_the_cache(monkeypatch, on):
    monkeypatch.setattr(generate, "search", lambda *a, **k: [hit()])
    monkeypatch.setattr(generate, "stream_chat", lambda *a, **k: iter(["Twenty days [a.pdf, p. 3]."]))
    _events(history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    assert on["lookups"] == 0 and on["stored"] == []


def test_lookup_store_and_invalidate_never_raise_when_the_database_fails(monkeypatch):
    _settings(monkeypatch)

    def broken():
        raise RuntimeError("database is down")

    monkeypatch.setattr(semantic_cache, "get_connection", broken)
    assert semantic_cache.lookup(vec(1.0), "demo", "fp") is None
    semantic_cache.store("q", vec(1.0), "demo", "fp", "a", False, [hit()], 1, 1, None)
    assert semantic_cache.invalidate("demo") == 0


def test_deleting_a_document_clears_the_cache_for_its_collection(monkeypatch):
    cleared = []

    class Cursor:
        rowcount = 1

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *a):
            return Cursor()

    monkeypatch.setattr(ingest, "get_connection", lambda: Conn())
    monkeypatch.setattr(ingest.semantic_cache, "invalidate", cleared.append)
    assert ingest.delete_document("a.pdf", "demo") is True
    assert cleared == ["demo"]


def test_deleting_a_missing_document_leaves_the_cache_alone(monkeypatch):
    class Cursor:
        rowcount = 0

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *a):
            return Cursor()

    monkeypatch.setattr(ingest, "get_connection", lambda: Conn())
    monkeypatch.setattr(ingest.semantic_cache, "invalidate", lambda c: pytest.fail("cache cleared"))
    assert ingest.delete_document("nope.pdf", "demo") is False


# ---- need the real database (docker compose up -d); skipped otherwise ----------------

@pytest.fixture
def db(monkeypatch):
    try:
        info = check_database()
    except Exception as exc:
        pytest.skip(f"database not available: {exc}")
    if info["pgvector_version"] is None:
        pytest.skip("pgvector is not installed")
    _settings(monkeypatch, semantic_cache=True)
    _wipe()
    yield
    _wipe()
    close_pool()


def _wipe():
    with get_connection() as conn:
        semantic_cache._ensure_table(conn)
        conn.execute("DELETE FROM answer_cache WHERE collection LIKE 'pytest-cache%'")


def _store(question="How many leave days?", vector=None, collection=COLLECTION, fp="fp", answer="Twenty days [a.pdf, p. 3]."):
    semantic_cache.store(question, vector or vec(1.0), collection, fp, answer, False, [hit()], 900, 20, "brief")


def test_a_stored_answer_is_found_again(db):
    _store()
    found = semantic_cache.lookup(vec(1.0), COLLECTION, "fp")
    assert found is not None and found.similarity == pytest.approx(1.0)
    assert found.answer == "Twenty days [a.pdf, p. 3]." and not found.refused
    assert found.hits == [hit()] and found.skill == "brief" and found.prompt_tokens == 900


def test_a_close_question_matches_and_a_different_one_does_not(db):
    _store(vector=vec(1.0, 0.0))
    assert semantic_cache.lookup(vec(1.0, 0.1), COLLECTION, "fp") is not None  # cosine 0.995
    assert semantic_cache.lookup(vec(1.0, 0.5), COLLECTION, "fp") is None      # cosine 0.894, below 0.95
    assert semantic_cache.lookup(vec(0.0, 1.0), COLLECTION, "fp") is None      # unrelated


def test_another_collection_or_fingerprint_never_matches(db):
    _store()
    assert semantic_cache.lookup(vec(1.0), "pytest-cache-other", "fp") is None
    assert semantic_cache.lookup(vec(1.0), COLLECTION, "other-fp") is None


def test_the_best_of_several_stored_questions_is_returned(db):
    _store(question="far", vector=vec(1.0, 0.2), answer="far answer")
    _store(question="near", vector=vec(1.0, 0.02), answer="near answer")
    assert semantic_cache.lookup(vec(1.0), COLLECTION, "fp").answer == "near answer"


def test_old_answers_are_ignored(db):
    _store()
    with get_connection() as conn:
        conn.execute("UPDATE answer_cache SET created_at = now() - interval '2 days' WHERE collection = %s", (COLLECTION,))
    assert semantic_cache.lookup(vec(1.0), COLLECTION, "fp") is None


def test_a_hit_is_counted(db):
    _store()
    semantic_cache.lookup(vec(1.0), COLLECTION, "fp")
    semantic_cache.lookup(vec(1.0), COLLECTION, "fp")
    with get_connection() as conn:
        count = conn.execute("SELECT hit_count FROM answer_cache WHERE collection = %s", (COLLECTION,)).fetchone()[0]
    assert count == 2


def test_invalidate_removes_the_collection_and_all_collection_answers_only(db):
    with get_connection() as conn:
        conn.execute("DELETE FROM answer_cache WHERE collection = '*'")
    _store(collection=COLLECTION)
    _store(collection="pytest-cache-other")
    _store(collection="*", question="asked across everything")
    removed = semantic_cache.invalidate(COLLECTION)
    assert removed == 2
    assert semantic_cache.lookup(vec(1.0), COLLECTION, "fp") is None
    assert semantic_cache.lookup(vec(1.0), "pytest-cache-other", "fp") is not None
    _wipe_star()


def _wipe_star():
    with get_connection() as conn:
        conn.execute("DELETE FROM answer_cache WHERE collection = '*' AND question = 'asked across everything'")


def test_the_table_keeps_only_the_newest_entries(db, monkeypatch):
    _settings(monkeypatch, semantic_cache=True, semantic_cache_max_entries=2)
    _store(question="one", vector=vec(1.0, 0.0, 1.0))
    _store(question="two", vector=vec(1.0, 0.0, 0.0, 1.0))
    _store(question="three", vector=vec(1.0, 0.0, 0.0, 0.0, 1.0))
    with get_connection() as conn:
        questions = {r[0] for r in conn.execute("SELECT question FROM answer_cache")}
    assert "one" not in questions and {"two", "three"} <= questions