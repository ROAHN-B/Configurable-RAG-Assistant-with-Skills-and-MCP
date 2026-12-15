import pytest

from app import generate, rewrite
from app.config import Settings
from app.llm import LLMError
from app.retrieval import Hit

HISTORY = [
    {"role": "user", "content": "What is a cross-encoder re-ranker?"},
    {"role": "assistant", "content": "It scores each (query, chunk) pair together [Tutorial-5_Answers.pdf, p. 7]."},
]


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setattr(rewrite, "get_settings", lambda: Settings(_env_file=None))


def fake_llm(reply, seen=None):
    def llm(system, messages):
        if seen is not None:
            seen.update(system=system, prompt=messages[0]["content"])
        return reply
    return llm


def test_no_history_means_no_model_call():
    def boom(*a, **k):
        pytest.fail("the model was called")

    result = rewrite.rewrite_question("What is RRF?", None, llm=boom)
    assert result.query == "What is RRF?" and not result.changed
    assert rewrite.rewrite_question("What is RRF?", [], llm=boom).query == "What is RRF?"


def test_a_follow_up_is_rewritten_and_the_model_sees_the_conversation():
    seen = {}
    result = rewrite.rewrite_question(
        "Why is it slow?", HISTORY, llm=fake_llm("Why is a cross-encoder re-ranker slow?", seen))
    assert result.query == "Why is a cross-encoder re-ranker slow?" and result.changed
    assert "User: What is a cross-encoder re-ranker?" in seen["prompt"]
    assert "Assistant: It scores each" in seen["prompt"]
    assert seen["prompt"].endswith("Last question: Why is it slow?")
    assert result.prompt_tokens > 0 and result.completion_tokens > 0


def test_a_question_that_is_already_clear_is_unchanged():
    result = rewrite.rewrite_question("What is RRF?", HISTORY, llm=fake_llm("what is  RRF?"))
    assert not result.changed


@pytest.mark.parametrize("reply, expected", [
    ('"Why is a cross-encoder slow?"', "Why is a cross-encoder slow?"),
    ("Standalone question: Why is a cross-encoder slow?", "Why is a cross-encoder slow?"),
    ("Why is a cross-encoder slow?\nBecause every pair needs its own pass.", "Why is a cross-encoder slow?"),
    ("", "Why is it slow?"),
    ("x" * 400, "Why is it slow?"),  # an essay is not a query
])
def test_replies_are_cleaned_or_ignored(reply, expected):
    assert rewrite.clean_reply(reply, "Why is it slow?") == expected


def test_a_failing_model_falls_back_to_the_original_question():
    def broken(*a, **k):
        raise LLMError("quota exceeded")

    result = rewrite.rewrite_question("Why is it slow?", HISTORY, llm=broken)
    assert result.query == "Why is it slow?" and result.failed and not result.changed


def test_only_the_latest_turns_are_sent_and_long_answers_are_cut(monkeypatch):
    monkeypatch.setattr(rewrite, "get_settings", lambda: Settings(_env_file=None, rewrite_history_turns=1))
    old = [{"role": "user", "content": "OLD QUESTION"}, {"role": "assistant", "content": "OLD ANSWER"}]
    long = [{"role": "user", "content": "recent"}, {"role": "assistant", "content": "word " * 500}]
    seen = {}
    rewrite.rewrite_question("and then?", old + long, llm=fake_llm("and then?", seen))
    assert "OLD" not in seen["prompt"] and "recent" in seen["prompt"] and "..." in seen["prompt"]
    assert len(seen["prompt"]) < 1000


def test_it_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(rewrite, "get_settings", lambda: Settings(_env_file=None, rewrite_queries=False))
    assert rewrite.rewrite_question("Why?", HISTORY, llm=lambda *a: pytest.fail("called")).query == "Why?"


# ---- inside the pipeline -----------------------------------------------------------------

def _hit():
    return Hit(1, "demo", "a.pdf", 3, "Rerank", "Cross-encoders are slow.", 0.8)


def test_search_uses_the_rewritten_query_but_the_prompt_keeps_the_users_question(monkeypatch):
    searched = {}
    monkeypatch.setattr(generate, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(generate, "search", lambda q, **k: searched.update(q=q) or [_hit()])
    monkeypatch.setattr(generate, "expand_hits", lambda hits: hits)
    monkeypatch.setattr(
        generate, "rewrite_question",
        lambda q, h: rewrite.Rewrite("Why is a cross-encoder slow?", True, prompt_tokens=50, completion_tokens=10))

    prepared = generate.prepare("Why is it slow?", HISTORY)
    assert searched["q"] == "Why is a cross-encoder slow?"
    assert prepared.messages[-1]["content"].endswith("Question: Why is it slow?")
    assert prepared.messages[:2] == HISTORY

    answer = generate.finish(prepared, "Every pair needs a pass [a.pdf, p. 3].", 5.0)
    assert answer.rewritten_query == "Why is a cross-encoder slow?"
    assert answer.prompt_tokens == prepared.prompt_tokens + 50  # the rewrite is counted in the cost


def test_an_unchanged_question_reports_no_rewrite(monkeypatch):
    monkeypatch.setattr(generate, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(generate, "search", lambda q, **k: [_hit()])
    monkeypatch.setattr(generate, "expand_hits", lambda hits: hits)
    prepared = generate.prepare("What is RRF?", None)
    assert generate.finish(prepared, "x [a.pdf, p. 3]", 1.0).rewritten_query is None