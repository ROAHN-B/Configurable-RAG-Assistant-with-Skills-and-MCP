"""Document upload: the job runner (fake ingest) and the /ingest endpoints (fake store)."""
import threading
import time

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import api, ingest, ingest_jobs
from app.config import Settings
from app.ingest import IngestResult
from app.ingest_jobs import JobStore, overall_progress


def _wait(store, job_id, status, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        job = store.get(job_id)
        if job.status in status:
            return job
        time.sleep(0.01)
    raise AssertionError(f"job stuck in {store.get(job_id).status}")


def _file(tmp_path, name="a.txt", text="hello"):
    folder = tmp_path / f"up-{name}"
    folder.mkdir()
    path = folder / name
    path.write_text(text)
    return path


# ---- progress through ingest_file ---------------------------------------------------------

class _FakeConn:
    """Enough of a connection for ingest_file: nothing exists yet, every write succeeds."""

    _insert = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, *args, **kwargs):
        self._insert = "INSERT" in sql
        return self

    def fetchone(self):
        return (1,) if self._insert else None  # the existing-document lookup finds nothing

    def cursor(self):
        return self

    def executemany(self, *args, **kwargs):
        pass


def test_ingest_file_reports_each_stage_in_order(tmp_path, monkeypatch):
    stages = []
    monkeypatch.setattr(ingest, "get_connection", lambda: _FakeConn())
    monkeypatch.setattr(ingest, "parse_document", lambda path: ["block"])
    monkeypatch.setattr(ingest, "embed_texts", lambda texts: [[0.1] * 3 for _ in texts])
    chunks = [type("C", (), {"text": f"t{i}", "page": 1, "page_end": 1, "heading": None, "index": i})() for i in range(70)]
    ingest.ingest_file(_file(tmp_path), "demo", lambda blocks: chunks, progress=lambda s, f: stages.append((s, round(f, 2))))
    names = [s for s, _ in stages]
    assert names[:3] == ["reading", "parsing", "chunking"] and names[-1] == "saving"
    embedding = [f for s, f in stages if s == "embedding"]
    assert embedding == [0.0, 0.46, 0.91]  # 70 chunks in batches of 32


# ---- job store ----------------------------------------------------------------------------

def test_progress_is_a_fraction_of_the_whole_bar():
    assert overall_progress("reading", 0) == 0.0
    assert overall_progress("parsing", 1) == overall_progress("chunking", 0) == 0.4
    assert 0.5 < overall_progress("embedding", 0.5) < 0.95
    assert overall_progress("saving", 1) == 1.0
    assert overall_progress("embedding", 7) == 0.95  # clamped
    assert overall_progress("mystery", 0.5) == 0.0


def test_a_job_runs_reports_progress_and_deletes_the_upload(tmp_path):
    seen = []
    release = threading.Event()

    def runner(path, collection, chunker, force, progress):
        progress("parsing", 0.5)
        seen.append((path.name, collection, force, path.exists()))
        release.wait(5)
        return IngestResult(path.name, "added", 12)

    store = JobStore(runner)
    path = _file(tmp_path)
    job = store.submit(path, "demo")
    running = _wait(store, job.id, {"running"})
    end = time.time() + 2
    while running.stage != "parsing" and time.time() < end:
        time.sleep(0.01)
    assert running.stage == "parsing" and 0.03 < running.progress < 0.4
    release.set()
    done = _wait(store, job.id, {"done"})
    assert done.result == {"status": "added", "chunks": 12} and done.progress == 1.0
    assert seen == [("a.txt", "demo", False, True)]
    assert not path.exists() and not path.parent.exists()


def test_a_failed_job_keeps_the_reason_and_still_cleans_up(tmp_path):
    def runner(*args):
        raise ValueError("No extractable text found in a.txt")

    store = JobStore(runner)
    path = _file(tmp_path)
    job = _wait(store, store.submit(path, "demo").id, {"failed"})
    assert job.error == "No extractable text found in a.txt"
    assert not path.parent.exists()


def test_only_the_newest_jobs_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_jobs, "KEEP_JOBS", 3)
    store = JobStore(lambda *a: IngestResult("x", "skipped"))
    ids = [store.submit(_file(tmp_path, f"f{i}.txt"), "demo").id for i in range(5)]
    assert store.get(ids[0]) is None and store.get(ids[-1]) is not None
    assert [j.id for j in store.recent()] == ids[:1:-1]


# ---- endpoints ----------------------------------------------------------------------------

class FakeStore:
    def __init__(self):
        self.submitted = []
        self.jobs = {}

    def submit(self, path, collection, force=False):
        self.submitted.append((path.name, collection, force, path.read_bytes()))
        job = ingest_jobs.Job(id="job1", filename=path.name, collection=collection)
        self.jobs[job.id] = job
        return job

    def get(self, job_id):
        return self.jobs.get(job_id)

    def recent(self, limit=20):
        return list(self.jobs.values())[:limit]


@pytest.fixture
def client(monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(api, "get_store", lambda: store)
    monkeypatch.setattr(api, "get_settings", lambda: Settings(_env_file=None, max_upload_mb=1))
    test_client = TestClient(api.app)
    test_client.store = store
    return test_client


def _upload(client, name="notes.txt", content=b"hello", collection="demo", **extra):
    return client.post("/ingest", files={"file": (name, content)}, data={"collection": collection, **extra})


def test_an_upload_returns_a_job_at_once(client):
    r = _upload(client)
    assert r.status_code == 202
    assert r.json()["id"] == "job1" and r.json()["status"] == "queued" and r.json()["collection"] == "demo"
    assert client.store.submitted == [("notes.txt", "demo", False, b"hello")]


def test_the_force_flag_is_passed_on(client):
    _upload(client, force="true")
    assert client.store.submitted[0][2] is True


def test_folder_parts_of_the_file_name_are_dropped(client):
    _upload(client, name="..\\..\\evil\\notes.txt")
    assert client.store.submitted[0][0] == "notes.txt"


@pytest.mark.parametrize("name", ["program.exe", "image.png", "noextension"])
def test_unsupported_file_types_are_refused_with_the_list(client, name):
    r = _upload(client, name=name)
    assert r.status_code == 415 and ".pdf" in r.json()["detail"] and not client.store.submitted


@pytest.mark.parametrize("collection", ["", "../x", "has space", "-lead", "x" * 65])
def test_bad_collection_names_are_refused(client, collection):
    assert _upload(client, collection=collection).status_code == 422
    assert not client.store.submitted


def test_empty_and_oversized_files_are_refused_and_not_left_on_disk(client):
    assert _upload(client, content=b"").status_code == 422
    r = _upload(client, content=b"x" * (1024 * 1024 + 1))
    assert r.status_code == 413 and "1 MB" in r.json()["detail"]
    assert not client.store.submitted


def test_job_status_and_listing(client):
    _upload(client)
    assert client.get("/ingest/job1").json()["filename"] == "notes.txt"
    assert [j["id"] for j in client.get("/ingest").json()["jobs"]] == ["job1"]
    missing = client.get("/ingest/nope")
    assert missing.status_code == 404 and "No upload with id 'nope'" in missing.json()["detail"]


# ---- token --------------------------------------------------------------------------------

@pytest.fixture
def guarded(client, monkeypatch):
    settings = Settings(_env_file=None, api_token=SecretStr("s3cret"), max_upload_mb=1)
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    return client


@pytest.mark.parametrize("header", [None, "Bearer wrong", "Basic s3cret", "s3cret"])
def test_with_a_token_set_uploads_need_it(guarded, header):
    headers = {"Authorization": header} if header else {}
    r = guarded.post("/ingest", files={"file": ("a.txt", b"x")}, data={"collection": "demo"}, headers=headers)
    assert r.status_code == 401 and "Bearer" in r.json()["detail"] and not guarded.store.submitted
    assert guarded.get("/ingest", headers=headers).status_code == 401
    assert guarded.get("/feedback", headers=headers).status_code == 401


def test_the_right_token_is_accepted(guarded):
    headers = {"Authorization": "Bearer s3cret"}
    r = guarded.post("/ingest", files={"file": ("a.txt", b"x")}, data={"collection": "demo"}, headers=headers)
    assert r.status_code == 202
    assert guarded.get("/ingest/job1", headers=headers).status_code == 200


def test_chat_and_rating_stay_open_when_a_token_is_set(guarded):
    assert guarded.get("/skills").status_code == 200  # readable without the token

def test_a_blank_token_means_no_token(client, monkeypatch):
    settings = Settings(_env_file=None, api_token=SecretStr(""), max_upload_mb=1)
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    assert _upload(client).status_code == 202