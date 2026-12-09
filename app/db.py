from contextlib import contextmanager
from functools import lru_cache
from typing import Generator

import psycopg
from pgvector.psycopg import register_vector
from psycopg.conninfo import conninfo_to_dict
from psycopg_pool import ConnectionPool, PoolTimeout

from app.config import get_settings


def _configure(conn: psycopg.Connection) -> None:
    # Lets us pass Python lists/numpy arrays as vectors and read them back.
    # Fails clearly if the `vector` extension is missing from the database.
    register_vector(conn)


@lru_cache
def get_pool() -> ConnectionPool:
    """Create the pool once per process and wait until a connection works."""
    url = get_settings().database_url
    pool = ConnectionPool(url, min_size=1, max_size=10, configure=_configure, open=False)
    try:
        pool.open(wait=True, timeout=10)
    except PoolTimeout as exc:
        pool.close()
        get_pool.cache_clear()  # do not cache a pool that never connected
        info = conninfo_to_dict(url)  # report host and db only, never the password
        raise RuntimeError(
            f"Could not connect to the database at {info.get('host')}:{info.get('port', 5432)}"
            f"/{info.get('dbname')}. Is it running? (docker compose up -d)"
        ) from exc
    return pool


@contextmanager
def get_connection() -> Generator[psycopg.Connection,None,None]:
    """Borrow a connection. Commits on success, rolls back if the block raises."""
    with get_pool().connection() as conn:
        yield conn


def close_pool() -> None:
    if get_pool.cache_info().currsize:
        get_pool().close()
        get_pool.cache_clear()


def check_database() -> dict:
    """Return what we expect to exist; used as a startup and health check."""
    with get_connection() as conn:
        version = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        tables = conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name IN ('documents', 'chunks') "
            "ORDER BY table_name"
        ).fetchall()
    return {
        "pgvector_version": version[0] if version else None,
        "tables": [t[0] for t in tables],
    }


if __name__ == "__main__":
    print(check_database())
    close_pool()