from pathlib import Path

import pytest

from app import skill_select
from app.skill_select import choose_skill
from app.skills import Skill


def skill(name, description):
    return Skill(name=name, description=description, instructions="", path=Path(f"{name}/SKILL.md"))


SKILLS = [
    skill("summary", "short summary for a manager"),
    skill("explain", "explain how a method works"),
]

# A toy embedding: one dimension per topic word, so similarity is easy to predict.
TOPICS = ["summary", "manager", "explain", "method"]


def fake_embed(texts):
    calls.append(list(texts))
    vectors = []
    for text in texts:
        v = [float(word in text.lower()) for word in TOPICS]
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        vectors.append([x / norm for x in v])
    return vectors


calls: list[list[str]] = []


@pytest.fixture(autouse=True)
def fresh_cache():
    skill_select._vectors.clear()
    calls.clear()


def test_picks_the_closest_description():
    choice = choose_skill("give me a summary for the manager", SKILLS, threshold=0.5, embed=fake_embed)
    assert choice.skill.name == "summary" and choice.score > 0.9
    assert set(choice.scores) == {"summary", "explain"}


def test_a_weak_match_means_no_skill_but_still_reports_the_score():
    choice = choose_skill("what is the weather", SKILLS, threshold=0.5, embed=fake_embed)
    assert choice.skill is None and choice.score == 0.0 and len(choice.scores) == 2


def test_the_threshold_decides():
    question = "explain the summary"  # similar to both skills, about 0.5 each
    assert choose_skill(question, SKILLS, threshold=0.3, embed=fake_embed, min_margin=0).skill is not None
    assert choose_skill(question, SKILLS, threshold=0.99, embed=fake_embed, min_margin=0).skill is None

def test_no_skills_means_no_choice_and_no_embedding():
    assert choose_skill("anything", [], embed=fake_embed).skill is None
    assert calls == []


def test_descriptions_are_embedded_once_until_they_change():
    choose_skill("a", SKILLS, threshold=0.5, embed=fake_embed)
    choose_skill("b", SKILLS, threshold=0.5, embed=fake_embed)
    skill_texts = [c for c in calls if len(c) == 2]
    assert len(skill_texts) == 1  # the two descriptions, embedded on the first call only

    edited = [skill("summary", "now about something else entirely"), SKILLS[1]]
    choose_skill("c", edited, threshold=0.5, embed=fake_embed)
    assert [len(c) for c in calls].count(1) == 4  # one question each call, plus the edited description

def test_the_threshold_decides():
    question = "explain the summary"  # similar to both skills, about 0.5 each
    assert choose_skill(question, SKILLS, threshold=0.3, embed=fake_embed, min_margin=0).skill is not None
    assert choose_skill(question, SKILLS, threshold=0.99, embed=fake_embed, min_margin=0).skill is None