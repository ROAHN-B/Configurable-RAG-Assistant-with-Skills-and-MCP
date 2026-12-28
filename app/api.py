"""Every request gets an id (taken from the X-Request-ID header or generated), returned in the
X-Request-ID response header and recorded in the request's trace.
"""
import json
import logging
from datetime import date
import hmac
import json
import logging
import queue
import re
import shutil
import tempfile
import threading
import uuid
from pathlib import Path, PureWindowsPath
from contextlib import asynccontextmanager
from typing import Literal
from dataclasses import dataclass
from app.db import check_database, list_collections, list_documents, get_connection
from app import services



import anyio
import psycopg
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from psycopg_pool import PoolTimeout

from app import generate, tracing, feedback
from app.config import get_settings
from app.generate import Answer
from app.llm import LLMError
from app.retrieval import Hit
from app.skill_select import choose_skill
from app.skills import Skill, get_registry
from app.ingest_jobs import get_store
from app import ingest as ingest_module
from app.parsing import SUPPORTED_SUFFIXES

logger = logging.getLogger("rag.api")

COLLECTION_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def require_token(request: Request) -> None:
    """Guard for the endpoints that change or reveal stored data. Open when API_TOKEN is unset."""
    token = get_settings().api_token
    if token is None or not token.get_secret_value():
        return
    scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and hmac.compare_digest(
        supplied.strip().encode(), token.get_secret_value().encode()
    ):
        return
    raise HTTPException(
        status_code=401,
        detail="Missing or wrong token: send the header 'Authorization: Bearer <API_TOKEN>'.",
        headers={"WWW-Authenticate": "Bearer"},
    )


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
    ingested_after: date | None = None

class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)  # the request_id of the answer being rated
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)
    question: str | None = Field(default=None, max_length=4000)
    answer: str | None = Field(default=None, max_length=20000)
    collection: str | None = Field(default=None, max_length=200)
    skill: str | None = Field(default=None, max_length=200)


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
    rewritten_question: str | None=None
    cached: bool = False
    cache_similarity: float | None = None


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
        rewritten_question=answer.rewritten_query,
        cached = answer.cached,
        cache_similarity=answer.cache_similarity,
    )


def _date_filter(request: ChatRequest) -> dict:
    return {"ingested_after": request.ingested_after} if request.ingested_after else {}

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
    await anyio.to_thread.run_sync(services.stop_all)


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
            **_date_filter(body),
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
                collection=_collection(body, selection.skill), 
                top_k=body.top_k,
                skill=selection.skill,
                **_date_filter(body),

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
                elif kind == "rewrite":
                    out.put(("rewrite",{"query":payload}))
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

@app.get("/collections")
def collections():
    return {"collections": list_collections()}



@app.post("/feedback")
def post_feedback(body: FeedbackRequest):
    """Rate an answer. Rating the same request_id again replaces the earlier rating."""
    row_id = feedback.save_feedback(**body.model_dump())
    return {"id": row_id, "request_id": body.request_id, "rating": body.rating}


@app.get("/feedback", dependencies=[Depends(require_token)])
def get_feedback(limit: int = Query(50, ge=1, le=500), rating: Literal["up", "down"] | None = None):
    """Stored ratings, newest first, with totals."""
    return feedback.list_feedback(limit, rating)



# ---- Document upload ----------------------------------------------------------------------

@app.post("/ingest", status_code=202, dependencies=[Depends(require_token)])
async def start_ingest(file: UploadFile = File(...), collection: str = Form(...), force: bool = Form(False)):
    """Upload one document. Returns a job at once; poll GET /ingest/{id} for its progress."""
    name = PureWindowsPath(file.filename or "").name  # drops any folder part, from either OS
    if not name:
        raise HTTPException(422, "The upload has no file name.")
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            415, f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}."
        )
    if not COLLECTION_NAME.match(collection):
        raise HTTPException(
            422, "Collection names use letters, digits, '-', '_' or '.', start with a letter or digit, "
                 "and are at most 64 characters."
        )
    limit = get_settings().max_upload_mb * 1024 * 1024
    folder = Path(tempfile.mkdtemp(prefix="upload-"))
    target, size = folder / name, 0
    try:
        with open(target, "wb") as out:
            while block := await file.read(1024 * 1024):
                size += len(block)
                if size > limit:
                    raise HTTPException(413, f"The file is larger than the {get_settings().max_upload_mb} MB limit.")
                out.write(block)
        if size == 0:
            raise HTTPException(422, "The file is empty.")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return get_store().submit(target, collection, force).to_dict()

@app.get("/documents", dependencies=[Depends(require_token)])
def documents(collection: str = Query(..., description="The collection to list.")):
    """The documents stored in one collection, newest first."""
    if not COLLECTION_NAME.match(collection):
        raise HTTPException(422, "Invalid collection name.")
    return {"collection": collection, "documents": list_documents(collection)}

@app.delete("/documents", dependencies=[Depends(require_token)])
def delete_document(
    collection: str = Query(..., description="The collection the document is in."),
    source: str = Query(..., min_length=1, description="The file name it was ingested under, e.g. handbook.pdf."),
):
    """Remove one document and all of its chunks. 404 if the collection has no such document."""
    if not COLLECTION_NAME.match(collection):
        raise HTTPException(422, "Invalid collection name.")
    if not ingest_module.delete_document(source, collection):
        raise HTTPException(404, f"No document '{source}' in collection '{collection}'. Use GET /collections to see what is stored.")
    return {"deleted": True, "collection": collection, "source": source}

@app.get("/ingest/{job_id}", dependencies=[Depends(require_token)])
def ingest_status(job_id: str):
    job = get_store().get(job_id)
    if job is None:
        raise HTTPException(404, f"No upload with id '{job_id}'. It may be from before a server restart.")
    return job.to_dict()


@app.get("/ingest", dependencies=[Depends(require_token)])
def ingest_jobs(limit: int = Query(20, ge=1, le=100)):
    return {"jobs": [j.to_dict() for j in get_store().recent(limit)]}


# ---- MCP server and Inspector switches (sidebar) ----------------------------------------

def _require_process_control() -> None:
    if not services.enabled():
        raise HTTPException(status_code=403, detail="Process control is off. Set PROCESS_CONTROL=1 in .env and restart the API.")


@app.get("/services", dependencies=[Depends(require_token)])
async def get_services():
    """State of the MCP server and Inspector. Needs the token because the Inspector link carries its own session key."""
    if not services.enabled():
        return {"enabled": False, "services": []}
    return {"enabled": True, "services": await anyio.to_thread.run_sync(services.list_services)}


@app.post("/services/{name}/{action}", dependencies=[Depends(require_token)])
async def control_service(name: str, action: Literal["start", "stop"]):
    _require_process_control()
    fn = services.start_service if action == "start" else services.stop_service
    try:
        return await anyio.to_thread.run_sync(fn, name)
    except services.ServiceError as exc:
        status = 404 if str(exc).startswith("Unknown service") else 409
        raise HTTPException(status_code=status, detail=str(exc)) from exc