"""Turn a follow-up question into a standalone search query, using the chat history."""
import logging
import re
import time
from dataclasses import dataclass

from app.chunking import estimate_tokens
from app.config import get_settings
from app.llm import LLMError, Message, complete

log = logging.getLogger("rag.rewrite")

MAX_QUERY_CHARS = 300  # a longer reply is an answer or an essay, not a search query
MAX_TURN_CHARS = 600   # long earlier answers are cut: the topic is in the first lines

REWRITE_SYSTEM = """You rewrite the last question of a conversation so that it can be understood on its own.

Rules:
1. Replace pronouns and vague references ("it", "they", "that method", "the second one", "and the cost?")
   with what they refer to in the conversation.
2. Keep the meaning and the wording of the question. Do not add facts, do not answer it, and do not
   widen or narrow what is asked.
3. If the question is already clear on its own, repeat it exactly.
4. Reply with the question only: one line, no quotes, no explanation."""


@dataclass(frozen=True)
class Rewrite:
    query: str  # what to search for
    changed: bool  # the query differs from the user's question
    failed: bool = False  # the model call failed, so the original question is used
    prompt_tokens: int = 0  # estimates, so the cost of the rewrite is counted
    completion_tokens: int = 0
    ms: float = 0.0


def _transcript(history: list[Message], turns: int) -> str:
    lines = []
    for message in history[-2 * turns:]:
        who = "User" if message["role"] == "user" else "Assistant"
        text = " ".join(message["content"].split())
        if len(text) > MAX_TURN_CHARS:
            text = text[:MAX_TURN_CHARS].rstrip() + " ..."
        lines.append(f"{who}: {text}")
    return "\n".join(lines)


def clean_reply(reply: str, original: str) -> str:
    """The model's one-line reply as a query, or the original question if it is not usable."""
    lines = [line.strip() for line in reply.strip().splitlines() if line.strip()]
    if not lines:
        return original
    query = re.sub(r"^(standalone question|rewritten question|question)\s*:\s*", "", lines[0], flags=re.IGNORECASE)
    query = query.strip().strip("\"'`").strip()
    if not query or len(query) > MAX_QUERY_CHARS:
        return original
    return query


def rewrite_question(question: str, history: list[Message] | None, llm=complete) -> Rewrite:
    """The standalone version of `question`, given the earlier turns. No history means no model call."""
    settings = get_settings()
    if not history or not settings.rewrite_queries or settings.rewrite_history_turns < 1:
        return Rewrite(question, changed=False)
    prompt = f"Conversation so far:\n{_transcript(history, settings.rewrite_history_turns)}\n\nLast question: {question}"
    start = time.perf_counter()
    try:
        reply = llm(REWRITE_SYSTEM, [{"role": "user", "content": prompt}]).strip()
    except LLMError as exc:
        log.warning("query rewriting failed, using the original question: %s", exc)
        return Rewrite(question, changed=False, failed=True, ms=(time.perf_counter() - start) * 1000)
    query = clean_reply(reply, question)
    return Rewrite(
        query,
        changed=" ".join(query.split()).lower() != " ".join(question.split()).lower(),
        prompt_tokens=estimate_tokens(REWRITE_SYSTEM) + estimate_tokens(prompt),
        completion_tokens=estimate_tokens(reply),
        ms=(time.perf_counter() - start) * 1000,
    )