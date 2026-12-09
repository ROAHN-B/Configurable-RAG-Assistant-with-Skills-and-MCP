import numpy as np
import pytest

from app import embeddings


class FakeModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
        self.calls.append((list(texts), batch_size, normalize_embeddings))
        return np.ones((len(texts), 3), dtype=np.float32)


def test_embed_texts_returns_plain_lists_and_requests_normalisation(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(embeddings, "_load_model", lambda: fake)
    out = embeddings.embed_texts(["a", "b"], batch_size=4)
    assert out == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    assert isinstance(out[0], list)
    assert fake.calls == [(["a", "b"], 4, True)]


def test_empty_input_does_not_load_the_model(monkeypatch):
    def boom():
        raise AssertionError("model must not load for empty input")

    monkeypatch.setattr(embeddings, "_load_model", boom)
    assert embeddings.embed_texts([]) == []


def test_embed_query_returns_single_vector(monkeypatch):
    monkeypatch.setattr(embeddings, "_load_model", lambda: FakeModel())
    assert embeddings.embed_query("q") == [1.0, 1.0, 1.0]


def test_dimension_mismatch_has_actionable_message():
    embeddings._check_dimension(1024, 1024)
    with pytest.raises(RuntimeError, match="schema.sql"):
        embeddings._check_dimension(768, 1024)