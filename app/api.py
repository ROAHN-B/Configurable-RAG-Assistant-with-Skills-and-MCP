"""Every request gets an id (taken from the X-Request-ID header or generated), returned in the
X-Request-ID response header and recorded in the request's trace.
"""
import json
import logging
import queue
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Literal
from dataclasses import dataclass


import anyio
import psycopg
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from psycopg_pool import PoolTimeout

from app import generate, tracing
from app.config import get_settings
from app.db import check_database, get_connection
from app.generate import Answer
from app.llm import LLMError
from app.retrieval import Hit
from app.skill_select import choose_skill
from app.skills import Skill, get_registry

logger = logging.getLogger("rag.api")


# ---- Request and response shapes ----------------------------------------------------

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    collection: str | None = None
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    top_k: int | None = Field(default=None, ge=1, le=20)
    skill: str | None = None


class Citation(BaseModel):
    index: int  # position in the list; `cited` in the final result refers to it
    label: str  # exactly what the answer writes in brackets, e.g. "file.pdf, p. 7-8"
    source: str
    page: int | None
    page_end: int | None
    heading: str | None
    score: float  # relevance (reranker score in rerank mode, else cosine)
    content: str  # the text the model was shown for this block
    cited: bool = False


class ChatResponse(BaseModel):
    request_id: str
    answer: str
    refused: bool
    citations: list[Citation]  # the blocks given to the model; `cited` marks those the answer uses
    unverified_citations: list[str]  # labels the answer cites that were never retrieved
    timings_ms: dict[str, float]
    usage: dict[str, int]
    skill : str | None= None
    skill_auto: bool = False
    skill_score: float | None= None


def _citations(hits: list[Hit], cited: set[int]) -> list[Citation]:
    return [
        Citation(
            index=i,
            label=generate.source_label(h),
            source=h.source,
            page=h.page,
            page_end=h.page_end,
            heading=h.heading,
            score=round(h.relevance, 4),
            content=h.content,
            cited=i in cited,
        )
        for i, h in enumerate(hits)
    ]


@dataclass
class Selection:
    """Which skill a request uses, and how it was picked."""

    skill: Skill | None = None
    auto: bool = False
    score: float | None = None

    def info(self) -> dict | None:
        if not self.skill:
            return None
        return {"name": self.skill.name, "auto": self.auto, "score": self.score}


def _response(answer: Answer, request_id: str, selection: Selection | None = None) -> ChatResponse:
    selection = selection or Selection()
    cited = set() if answer.refused else set(generate.cited_indexes(answer.text, answer.hits))
    return ChatResponse(
        request_id=request_id,
        answer=answer.text,
        refused=answer.refused,
        citations=[] if answer.refused else _citations(answer.hits, cited),
        unverified_citations=answer.unverified_citations,
        timings_ms={
            "retrieval": round(answer.retrieval_ms, 1),
            "generation": round(answer.generation_ms, 1),
            "total": round(answer.retrieval_ms + answer.generation_ms, 1),
        },
        usage={"prompt_tokens": answer.prompt_tokens, "completion_tokens": answer.completion_tokens},
        skill=selection.skill.name if selection.skill else None,
        skill_auto=selection.auto and selection.skill is not None,
        skill_score=selection.score if selection.skill else None,
    )


def _history(request: ChatRequest) -> list[dict]:
    return [m.model_dump() for m in request.history]

def _collection(request: ChatRequest, skill: Skill | None = None) -> str | None:
    """The collection to search. The request's own choice wins ("*" means every collection), then the
    skill's, then DEFAULT_COLLECTION. None lets the pipeline apply the skill's collection."""
    if request.collection:
        return request.collection
    if skill and skill.collection:
        return None
    return get_settings().default_collection


def _unknown_skill(name: str) -> ValueError:
    available = ", ".join(s.name for s in get_registry().skills()) or "none"
    return ValueError(f"Unknown skill '{name}'. Available skills: {available}.")


def _check_skill_name(request: ChatRequest) -> None:
    """Reject a skill name that does not exist, before any work is done."""
    wanted = (request.skill or "").strip()
    if wanted and wanted.lower() != "auto" and not get_registry().get(wanted):
        raise _unknown_skill(wanted)


def _select_skill(request: ChatRequest) -> Selection:
    wanted = (request.skill or "").strip()
    if not wanted:
        return Selection()
    registry = get_registry()
    if wanted.lower() == "auto":
        with tracing.span("select_skill") as step:
            choice = choose_skill(request.question, registry.skills())
            step.set(
                chosen=choice.skill.name if choice.skill else None,
                best_score=round(choice.score, 3),
                margin = round(choice.margin, 3),
                scores={name: round(value, 3) for name, value in choice.scores.items()},
            )
        return Selection(choice.skill, auto=True, score=round(choice.score, 3))
    skill = registry.get(wanted)
    if not skill:
        raise _unknown_skill(wanted)
    return Selection(skill)

# ---- App set-up -----------------------------------------------------------------------

def _warm_up(app: FastAPI) -> None:
    """Connect to the database and load the models now, so the first question is not slow."""
    status = {"database": False, "embedding_model": False, "reranker": None}
    try:
        check_database()
        status["database"] = True
    except Exception as exc:  # noqa: BLE001 - the server should still start; /health reports it
        logger.error("database not reachable at start-up: %s", exc)
    try:
        from app.embeddings import embed_query

        embed_query("warm up")
        status["embedding_model"] = True
    except Exception as exc:  # noqa: BLE001
        logger.error("embedding model failed to load: %s", exc)
    if get_settings().retrieval_mode == "rerank":
        try:
            from app import rerank

            rerank._load_model()
            status["reranker"] = True
        except Exception as exc:  # noqa: BLE001
            status["reranker"] = False
            logger.error("reranker failed to load: %s", exc)
    app.state.status = status
    logger.info("start-up checks: %s", status)


@asynccontextmanager
async def lifespan(app: FastAPI):
    tracing.setup_logging(get_settings().log_level)
    logging.basicConfig(level=get_settings().log_level)
    await anyio.to_thread.run_sync(_warm_up, app)
    yield


app = FastAPI(title="Configurable RAG Assistant", version="0.1.0", lifespan=lifespan)
app.state.status = {}
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    return response


def _error(status: int, message: str, request: Request) -> JSONResponse:
    return JSONResponse(
        {"detail": message, "request_id": getattr(request.state, "request_id", None)}, status_code=status
    )


@app.exception_handler(LLMError)
async def llm_error_handler(request: Request, exc: LLMError):
    return _error(502, str(exc), request)


@app.exception_handler(psycopg.OperationalError)
@app.exception_handler(PoolTimeout)
async def database_error_handler(request: Request, exc: Exception):
    logger.error("database error: %s", exc)
    return _error(503, "The database is unavailable. Is it running?", request)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return _error(422, str(exc), request)


# ---- Endpoints --------------------------------------------------------------------------

@app.get("/health")
def health():
    settings = get_settings()
    body = {
        "llm": {
            "provider": settings.llm_provider,
            "model": settings.gemini_model if settings.llm_provider == "gemini" else settings.ollama_model,
        },
        "retrieval_mode": settings.retrieval_mode,
        "models_loaded": getattr(app.state, "status", {}),
    }
    try:
        body["database"] = check_database()
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"status": "degraded", "database_error": str(exc), **body}, status_code=503)
    return {"status": "ok", **body}


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request):
    request_id = request.state.request_id
    with tracing.trace("POST /chat", request_id=request_id, skill_requested=body.skill):
        selection = _select_skill(body)
        answer = generate.answer_question(
            body.question,
            history=_history(body),
            collection=_collection(body, selection.skill),
            top_k=body.top_k,
            skill=selection.skill,
        )
    return _response(answer, request_id, selection)


@app.get("/skills")
def skills():
    """The skills that are loaded, and the reason for any that could not be."""
    registry = get_registry()
    return {"skills": [s.summary() for s in registry.skills()], "errors": registry.errors()}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _produce(body: ChatRequest, request_id: str, out: queue.Queue, stop: threading.Event) -> None:
    """Run the whole traced request in this one thread and put events on the queue."""
    try:
        with tracing.trace(
            "POST /chat/stream", request_id=request_id, question=tracing.content(body.question), skill_requested=body.skill
        ) as request_trace:
            selection = _select_skill(body)
            for kind, payload in generate.stream_answer(
                body.question, 
                history=_history(body), 
                collection=body.collection, 
                top_k=body.top_k,
                skill=selection.skill,
            ):
                if stop.is_set():  # the client went away
                    request_trace.set(cancelled=True)
                    return
                if kind == "sources":
                    out.put(("sources", 
                             {"request_id": request_id, 
                              "citations": [c.model_dump() for c in _citations(payload, set())],
                              "skill":selection.info(),
                              }))
                elif kind == "token":
                    out.put(("token", {"text": payload}))
                else:
                    final = _response(payload, request_id, selection)
                    request_trace.set(refused=final.refused, prompt_tokens=payload.prompt_tokens, completion_tokens=payload.completion_tokens)
                    cited = [c.index for c in final.citations if c.cited]
                    out.put(("done", {**final.model_dump(exclude={"citations"}), "cited": cited}))
    except (LLMError, ValueError) as exc:
        out.put(("error", {"message": str(exc), "request_id": request_id}))
    except Exception:  # noqa: BLE001 - report to the client, keep the details in the log
        logger.exception("streaming request %s failed", request_id)
        out.put(("error", {"message": "Internal error while answering.", "request_id": request_id}))
    finally:
        out.put(None)


@app.post("/chat/stream")
def chat_stream(body: ChatRequest, request: Request):
    """Server-sent events: `sources`, then many `token`, then `done` (or `error`)."""
    request_id = request.state.request_id
    _check_skill_name(body)
    out: queue.Queue = queue.Queue()
    stop = threading.Event()
    threading.Thread(target=_produce, args=(body, request_id, out, stop), daemon=True).start()

    def events():
        try:
            while (item := out.get()) is not None:
                yield _sse(*item)
        finally:
            stop.set()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def list_collections() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT d.collection, count(*) AS documents, coalesce(sum(c.n), 0) AS chunks, max(d.ingested_at)
            FROM documents d
            LEFT JOIN (SELECT document_id, count(*) AS n FROM chunks GROUP BY document_id) c
                   ON c.document_id = d.id
            GROUP BY d.collection ORDER BY d.collection
            """
        ).fetchall()
    return [
        {"name": r[0], "documents": r[1], "chunks": int(r[2]), "last_ingested": r[3].isoformat() if r[3] else None}
        for r in rows
    ]


@app.get("/collections")
def collections():
    return {"collections": list_collections()}