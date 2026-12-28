"""The logic behind the MCP tools: search, ask, list collections, list skills.

Kept free of the MCP library on purpose. The server (app/mcp_server.py) only wires these
functions to a transport, so they can be unit tested with plain function calls.

Every problem a caller can fix raises ToolError with a message that says what was wrong and what
to do. The MCP client shows that message to the model, so it can correct itself and retry.
"""
import psycopg
from psycopg_pool import PoolTimeout
from datetime import date

from app import generate, tracing
from app.config import get_settings
from app.db import list_collections as db_list_collections
from app.llm import LLMError
from app.retrieval import Hit, search
from app.skill_select import choose_skill
from app.skills import Skill, get_registry

MAX_TOP_K = 20
ALLOWED_FILTERS = ("source", "ingested_after")  # what retrieval can filter on today (see app/retrieval.py)
AUTO = "auto"
_DB_DOWN = "The document database is unavailable. Ask the operator to start it."


class ToolError(Exception):
    """A failure whose message is meant to be read by the caller (a person or a model)."""


# ---- Helpers ----------------------------------------------------------------------------

def _database_guard(func):
    """Turn infrastructure failures into one clear message instead of a stack trace."""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except LLMError as exc:  # first: LLMError is a RuntimeError too
            raise ToolError(f"The language model failed: {exc}") from exc
        except (psycopg.OperationalError, PoolTimeout) as exc:
            raise ToolError(_DB_DOWN) from exc
        except RuntimeError as exc:  # app.db.get_pool raises this when it cannot connect
            if "database" not in str(exc).lower():
                raise
            raise ToolError(_DB_DOWN) from exc
    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper


def _check_top_k(top_k: int | None) -> int | None:
    if top_k is None:
        return None
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        raise ToolError(f"top_k must be a whole number from 1 to {MAX_TOP_K}, got {top_k!r}.")
    return top_k


def _check_text(value: str | None, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{name} is required and must be a non-empty string.")
    return value.strip()


def _check_filters(filters: dict | None) -> dict:
    """Validate the filters and return them as keyword arguments for retrieval.search."""
    if not filters:
        return {"source": None}
    if not isinstance(filters, dict):
        raise ToolError('filters must be an object such as {"source": "handbook.pdf"}.')
    unknown = sorted(set(filters) - set(ALLOWED_FILTERS))
    if unknown:
        raise ToolError(f"Unknown filter(s): {', '.join(unknown)}. Supported filters: {', '.join(ALLOWED_FILTERS)}.")
    source = filters.get("source")
    if source is not None and (not isinstance(source, str) or not source.strip()):
        raise ToolError('filters.source must be a file name such as "handbook.pdf".')
    checked = {"source": source.strip() if source else None}
    after = filters.get("ingested_after")
    if after is not None:
        try:
            checked["ingested_after"] = date.fromisoformat(after)
        except (TypeError, ValueError):
            raise ToolError('filters.ingested_after must be a date such as "2026-12-01" (YYYY-MM-DD).') from None
    return checked


def _check_collection(collection: str | None) -> None:
    """An explicit collection must exist; "*" means every collection."""
    if not collection or collection == generate.ALL_COLLECTIONS:
        return
    known = [c["name"] for c in db_list_collections()]
    if collection not in known:
        available = ", ".join(known) if known else "none yet"
        raise ToolError(f"Unknown collection '{collection}'. Available collections: {available}. Use list_collections to see them.")


def _search_collection(collection: str | None) -> str | None:
    """None means the default collection; "*" means all of them (None for the search code)."""
    if collection is None:
        return get_settings().default_collection
    return None if collection == generate.ALL_COLLECTIONS else collection


def _citation(hit: Hit) -> dict:
    return {
        "label": generate.source_label(hit),
        "source": hit.source,
        "page": hit.page,
        "page_end": hit.page_end,
        "heading": hit.heading,
        "collection": hit.collection,
        "score": round(hit.relevance, 4),
        "content": hit.content,
    }


def _resolve_skill(question: str, skill: str | None) -> tuple[Skill | None, dict | None]:
    """The skill to use and how it was chosen. None means no skill; "auto" picks by description."""
    wanted = (skill or "").strip()
    if not wanted:
        return None, None
    registry = get_registry()
    if wanted.lower() == AUTO:
        choice = choose_skill(question, registry.skills())
        if not choice.skill:
            return None, {"name": None, "auto": True, "score": round(choice.score, 3)}
        return choice.skill, {"name": choice.skill.name, "auto": True, "score": round(choice.score, 3)}
    found = registry.get(wanted)
    if not found:
        names = ", ".join(s.name for s in registry.skills()) or "none"
        raise ToolError(f"Unknown skill '{wanted}'. Available skills: {names}. Use \"{AUTO}\" to pick one automatically, or leave skill empty.")
    return found, {"name": found.name, "auto": False, "score": None}


# ---- The four tools ---------------------------------------------------------------------

@_database_guard
def list_collections() -> dict:
    """Every collection with its document and chunk counts, and the default one."""
    return {"collections": db_list_collections(), "default": get_settings().default_collection}


def list_skills() -> dict:
    """Every skill that loaded, and a message for each one that did not."""
    registry = get_registry()
    return {"skills": [s.summary() for s in registry.skills()], "errors": registry.errors()}


@_database_guard
def search_documents(
    query: str,
    collection: str | None = None,
    top_k: int | None = None,
    filters: dict | None = None,
) -> dict:
    """The most relevant chunks for a query, each with its citation label. No answer is written."""
    query = _check_text(query, "query")
    top_k = _check_top_k(top_k)
    source = _check_filters(filters)
    _check_collection(collection)
    with tracing.trace("mcp.search_documents", collection=collection, query=tracing.content(query)) as request:
        applied = _check_filters(filters)
        hits = search(query, _search_collection(collection), top_k, **applied)
        request.set(hits=len(hits), chunks=tracing.chunk_summaries(hits))
    return {"query": query, "count": len(hits), "results": [_citation(h) for h in hits]}


@_database_guard
def ask(
    question: str,
    collection: str | None = None,
    skill: str | None = None,
    top_k: int | None = None,
) -> dict:
    """A cited answer written from the documents, or the refusal "Not found in the documents."."""
    question = _check_text(question, "question")
    top_k = _check_top_k(top_k)
    _check_collection(collection)
    chosen, skill_info = _resolve_skill(question, skill)
    # An explicit collection wins, then the skill's own, then the default (same rule as the HTTP API).
    if collection is not None:
        searched = collection
    elif chosen and chosen.collection:
        searched = None  # the pipeline applies the skill's collection
    else:
        searched = get_settings().default_collection
    answer = generate.answer_question(question, None, searched, top_k, chosen)
    cited = [] if answer.refused else generate.cited_indexes(answer.text, answer.hits)
    return {
        "answer": answer.text,
        "refused": answer.refused,
        "citations": [_citation(answer.hits[i]) for i in cited],
        "skill": skill_info,
        "unverified_citations": answer.unverified_citations,
        "cached":answer.cached,
        "timings_ms": {"retrieval": round(answer.retrieval_ms, 1), "generation": round(answer.generation_ms, 1)},
    }