"""Auto-selection: pick the skill whose description is closest in meaning to the question."""
from collections.abc import Callable
from dataclasses import dataclass, field

from app.config import get_settings
from app.skills import Skill

# Embeddings of skill descriptions, kept until the description changes (hot reload edits the text,
# which makes a new key).
_vectors: dict[tuple[str, str], list[float]] = {}


@dataclass(frozen=True)
class Choice:
    skill: Skill | None  # None when nothing matched clearly enough
    score: float  # similarity of the best match, even when it was not used
    scores: dict[str, float] = field(default_factory=dict)  # every skill's similarity
    margin: float = 0.0  # how far the best match is ahead of the runner-up


def _skill_text(skill: Skill) -> str:
    return f"{skill.name.replace('-', ' ')}: {skill.description}"


def _default_embed(texts: list[str]) -> list[list[float]]:
    from app.embeddings import embed_texts  # imported here: it loads the model

    return embed_texts(texts)


def _similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # vectors are normalised, so this is the cosine


def choose_skill(
    question: str,
    skills: list[Skill],
    threshold: float | None = None,
    embed: Callable[[list[str]], list[list[float]]] | None = None,
    min_margin: float | None = None,
) -> Choice:
    if not skills:
        return Choice(None, 0.0)
    embed = embed or _default_embed
    settings = get_settings()
    threshold = settings.skill_match_threshold if threshold is None else threshold
    min_margin = settings.skill_match_margin if min_margin is None else min_margin

    missing = [s for s in skills if (s.name, s.description) not in _vectors]
    if missing:
        for skill, vector in zip(missing, embed([_skill_text(s) for s in missing])):
            _vectors[(skill.name, skill.description)] = vector
    query = embed([question])[0]

    scores = {s.name: _similarity(query, _vectors[(s.name, s.description)]) for s in skills}
    best = max(skills, key=lambda s: scores[s.name])
    ordered = sorted(scores.values(), reverse=True)
    margin = ordered[0] - ordered[1] if len(ordered) > 1 else ordered[0]
    clear = scores[best.name] >= threshold and margin >= min_margin
    return Choice(best if clear else None, scores[best.name], scores, margin)

if __name__ == "__main__":
    import argparse
    import sys

    from app.skills import get_registry

    parser = argparse.ArgumentParser(description="Show which skill would be picked for each question.")
    parser.add_argument("questions", nargs="+")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    available = get_registry().skills()
    limit = get_settings().skill_match_threshold
    print(f"threshold: {limit}   margin: {get_settings().skill_match_margin}   skills: {', '.join(s.name for s in available) or 'none'}\n")
    for text in args.questions:
        result = choose_skill(text, available)
        ranked = sorted(result.scores.items(), key=lambda item: -item[1])
        print(text)
        print("  " + "   ".join(f"{name} {value:.3f}" for name, value in ranked))
        verdict = result.skill.name if result.skill else "no skill (too weak or too close)"
        print(f"  -> {verdict}   (best {result.score:.3f}, margin {result.margin:.3f})\n")