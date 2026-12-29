import pytest

from app.config import get_settings


@pytest.fixture(autouse=True)
def _semantic_cache_off(monkeypatch):
    """Tests must not depend on the developer's .env: with the cache on they would read and write
    the real answer_cache table. Tests of the cache switch it on themselves."""
    monkeypatch.setenv("SEMANTIC_CACHE", "0")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()