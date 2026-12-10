import pytest

from app import ingest
from app.db import check_database, close_pool, get_connection

COLLECTION = "pytest-ingest"  # tests only ever touch this collection


def fake_embed(texts):
    # Deterministic, non-zero 1024-dim vectors; avoids loading the real model in tests.
    return [[0.001 + (len(t) % 10) / 100] * 1024 for t in texts]


# ---- no database needed -------------------------------------------------------------

def test_file_hash_depends_on_content(tmp_path):
    a, b, c = tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "c.txt"
    a.write_text("same"), b.write_text("same"), c.write_text("different")
    assert ingest.file_hash(a) == ingest.file_hash(b) != ingest.file_hash(c)


def test_collect_files_filters_and_recurses(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ["b.md", "a.txt", "image.png", "sub/c.html", "sub/notes.xyz"]:
        (tmp_path / name).write_text("x")
    names = [p.name for p in ingest.collect_files(tmp_path)]
    assert names == ["a.txt", "b.md", "c.html"]
    assert ingest.collect_files(tmp_path / "a.txt") == [tmp_path / "a.txt"]


def test_unsupported_type_fails_before_touching_the_database(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "get_connection", lambda: pytest.fail("database was used"))
    f = tmp_path / "data.xyz"
    f.write_text("x")
    with pytest.raises(ValueError, match="Unsupported file type"):
        ingest.ingest_file(f, COLLECTION)


# ---- need the real database (docker compose up -d); skipped otherwise ----------------

@pytest.fixture
def db(monkeypatch):
    try:
        info = check_database()
    except Exception as exc:
        pytest.skip(f"database not available: {exc}")
    if info["pgvector_version"] is None or len(info["tables"]) != 2:
        pytest.skip("database schema not applied")
    monkeypatch.setattr(ingest, "embed_texts", fake_embed)
    _wipe()
    yield
    _wipe()
    close_pool()


def _wipe():
    with get_connection() as conn:
        conn.execute("DELETE FROM documents WHERE collection = %s", (COLLECTION,))


def _count(table):
    with get_connection() as conn:
        return conn.execute(
            f"SELECT count(*) FROM {table} WHERE collection = %s", (COLLECTION,)
        ).fetchone()[0]


def _doc(tmp_path, text):
    f = tmp_path / "policy.md"
    f.write_text(text, encoding="utf-8")
    return f


def test_add_then_skip_unchanged(db, tmp_path):
    f = _doc(tmp_path, "# Policy\n\nEmployees get 20 days of leave.\n")
    first = ingest.ingest_file(f, COLLECTION)
    assert (first.status, first.chunks) == ("added", 1)
    assert _count("documents") == 1 and _count("chunks") == 1

    again = ingest.ingest_file(f, COLLECTION)
    assert again.status == "skipped"
    assert _count("chunks") == 1  # nothing duplicated


def test_changed_file_replaces_its_chunks(db, tmp_path):
    f = _doc(tmp_path, "# Policy\n\nOld text.\n")
    ingest.ingest_file(f, COLLECTION)
    f.write_text("# Policy\n\nNew text about sick leave.\n", encoding="utf-8")
    result = ingest.ingest_file(f, COLLECTION)

    assert result.status == "updated"
    assert _count("documents") == 1 and _count("chunks") == 1
    with get_connection() as conn:
        content = conn.execute(
            "SELECT content FROM chunks WHERE collection = %s", (COLLECTION,)
        ).fetchone()[0]
    assert "sick leave" in content and "Old text" not in content


def test_delete_removes_document_and_chunks(db, tmp_path):
    ingest.ingest_file(_doc(tmp_path, "# P\n\nSome text.\n"), COLLECTION)
    assert ingest.delete_document("policy.md", COLLECTION) is True
    assert _count("documents") == 0 and _count("chunks") == 0
    assert ingest.delete_document("policy.md", COLLECTION) is False


def test_same_file_name_in_two_collections_is_independent(db, tmp_path):
    f = _doc(tmp_path, "# P\n\nSome text.\n")
    ingest.ingest_file(f, COLLECTION)
    other = ingest.ingest_file(f, COLLECTION + "-b")
    try:
        assert other.status == "added"
    finally:
        ingest.delete_document("policy.md", COLLECTION + "-b")


def test_chunker_registry_names():
    from app.ingest import CHUNKERS
    from app.chunking import chunk_fixed, chunk_semantic

    assert CHUNKERS == {"fixed": chunk_fixed, "semantic": chunk_semantic}


def test_force_reingests_an_unchanged_file(db, tmp_path):
    f = _doc(tmp_path, "# Policy\n\nEmployees get 20 days of leave.\n")
    ingest.ingest_file(f, COLLECTION)
    assert ingest.ingest_file(f, COLLECTION).status == "skipped"
    again = ingest.ingest_file(f, COLLECTION, force=True)
    assert again.status == "updated" and _count("chunks") == 1


def test_page_range_is_stored(db, monkeypatch, tmp_path):
    from app.chunking import Chunk

    monkeypatch.setattr(ingest, "parse_document", lambda p: [])
    chunker = lambda blocks: [Chunk("spans two pages", 10, "H", 0, 11)]  # noqa: E731
    ingest.ingest_file(_doc(tmp_path, "x"), COLLECTION, chunker)
    with get_connection() as conn:
        row = conn.execute(
            "SELECT page, page_end FROM chunks WHERE collection = %s", (COLLECTION,)
        ).fetchone()
    assert row == (10, 11)