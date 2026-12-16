from types import SimpleNamespace

from scripts import prefetch_models as pm


def _settings(mode="rerank"):
    return SimpleNamespace(retrieval_mode=mode, reranker_model="the-reranker", embedding_model="the-embedder")


def test_the_reranker_is_only_fetched_when_it_is_used(monkeypatch):
    monkeypatch.setattr(pm, "get_settings", lambda: _settings("hybrid"))
    assert pm.prefetch_reranker() is None


def test_the_parser_step_is_skipped_without_a_sample_pdf(monkeypatch, tmp_path):
    monkeypatch.setattr(pm, "SAMPLE_DIR", tmp_path)
    assert pm.prefetch_parser() is None


def test_every_step_runs_and_success_is_exit_code_zero(monkeypatch, capsys):
    monkeypatch.setattr(pm, "prefetch_embeddings", lambda: "the-embedder")
    monkeypatch.setattr(pm, "prefetch_reranker", lambda: None)
    monkeypatch.setattr(pm, "prefetch_parser", lambda: "docling")
    assert pm.main() == 0
    out = capsys.readouterr().out
    assert "ok       embedding model: the-embedder" in out and "skipped  reranker" in out


def test_one_failure_does_not_stop_the_others(monkeypatch, capsys):
    def boom():
        raise OSError("no network")

    monkeypatch.setattr(pm, "prefetch_embeddings", boom)
    monkeypatch.setattr(pm, "prefetch_reranker", lambda: "the-reranker")
    monkeypatch.setattr(pm, "prefetch_parser", lambda: "docling")
    assert pm.main() == 1
    out = capsys.readouterr().out
    assert "FAILED   embedding model: no network" in out and "ok       reranker" in out and "ok       PDF parser" in out