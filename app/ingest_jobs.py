"""Background ingestion for uploaded files, with progress a client can poll."""
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app import tracing
from app.ingest import CHUNKERS, IngestResult, ingest_file

# Where each stage sits on the 0..1 progress bar. Parsing (Docling) and embedding dominate.
STAGE_RANGES = {
    "reading": (0.00, 0.03),
    "parsing": (0.03, 0.40),
    "chunking": (0.40, 0.50),
    "embedding": (0.50, 0.95),
    "saving": (0.95, 1.00),
}
KEEP_JOBS = 100

Runner = Callable[..., IngestResult]


@dataclass
class Job:
    id: str
    filename: str
    collection: str
    status: str = "queued"  # queued -> running -> done | failed
    stage: str = "queued"
    progress: float = 0.0  # 0 to 1
    result: dict | None = None  # {"status": "added|updated|skipped", "chunks": n} once done
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def overall_progress(stage: str, fraction: float) -> float:
    low, high = STAGE_RANGES.get(stage, (0.0, 0.0))
    return round(low + (high - low) * max(0.0, min(1.0, fraction)), 3)


class JobStore:
    def __init__(self, runner: Runner = ingest_file, workers: int = 1):
        self._runner = runner
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ingest")
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()

    def submit(self, path: Path, collection: str, force: bool = False) -> Job:
        """Queue one file. The file (and its temporary folder) is deleted when the job ends."""
        job = Job(id=uuid.uuid4().hex[:12], filename=path.name, collection=collection)
        with self._lock:
            self._jobs[job.id] = job
            while len(self._jobs) > KEEP_JOBS:
                self._jobs.popitem(last=False)
        self._pool.submit(self._run, job, path, force)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def recent(self, limit: int = 20) -> list[Job]:
        with self._lock:
            return list(reversed(self._jobs.values()))[:limit]

    def _set(self, job: Job, **changes) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(job, key, value)

    def _run(self, job: Job, path: Path, force: bool) -> None:
        def progress(stage: str, fraction: float) -> None:
            self._set(job, stage=stage, progress=overall_progress(stage, fraction))

        self._set(job, status="running", stage="reading")
        outcome: dict = {}
        try:
            with tracing.trace("ingest_upload", file=job.filename, collection=job.collection) as request:
                result = self._runner(path, job.collection, CHUNKERS["semantic"], force, progress)
                request.set(status=result.status, chunks=result.chunks)
            outcome = dict(status="done", stage="done", progress=1.0,
                           result={"status": result.status, "chunks": result.chunks})
        except Exception as exc:  # noqa: BLE001 - the message goes to the person who uploaded
            outcome = dict(status="failed", stage="failed", error=str(exc) or type(exc).__name__)
        finally:
            shutil.rmtree(path.parent, ignore_errors=True)  # before the final status, so "done" means cleaned up
        self._set(job, finished_at=time.time(), **outcome)


_store: JobStore | None = None


def get_store() -> JobStore:
    global _store
    if _store is None:
        _store = JobStore()
    return _store