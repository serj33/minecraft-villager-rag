import json
from types import SimpleNamespace

import numpy as np
import pytest

from villager_rag.config import load_settings
from villager_rag.corpus import load_corpus, validate_records
from villager_rag.embeddings import embed_texts
from villager_rag.generation import answer_pair, format_context
from villager_rag.index import load_index
from villager_rag.search import cosine_similarity, search


def row(id="A", vector=None):
    result = {"id": id, "text": "text", "source": "source", "section": "section"}
    if vector is not None:
        result["embedding"] = vector
    return result


def test_config_from_env_file(tmp_path):
    path = tmp_path / ".env"
    path.write_text("LLM_API_KEY=k\nLLM_BASE_URL=https://llm\nLLM_MODEL=m\nEMBEDDING_BASE_URL=https://emb\nEMBEDDING_MODEL=e\n", encoding="utf-8")
    config = load_settings(path)
    assert config.llm_model == "m" and config.embedding_base_url == "https://emb"


def test_config_reports_missing(tmp_path, monkeypatch):
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        load_settings(tmp_path / "absent")


def test_corpus_load_and_validation(tmp_path):
    p = tmp_path / "corpus.json"
    p.write_text(json.dumps([row()]), encoding="utf-8")
    assert load_corpus(p)[0]["id"] == "A"
    with pytest.raises(ValueError):
        validate_records([row(), row()])


def test_cosine_similarity_and_errors():
    assert cosine_similarity([1, 0], [4, 0]) == pytest.approx(1)
    with pytest.raises(ValueError):
        cosine_similarity([1], [1, 2])
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 0])


def test_search_top_three_and_empty():
    rows = [row(str(i), [1, i / 10]) for i in range(5)]
    assert len(search([1, 0], rows)) == 3
    assert search([1], []) == []


def test_embeddings_are_sorted_by_api_index():
    client = SimpleNamespace(embeddings=SimpleNamespace(create=lambda **_: SimpleNamespace(data=[SimpleNamespace(index=1, embedding=[0, 2]), SimpleNamespace(index=0, embedding=[3, 0])])))
    assert embed_texts(client, "m", ["a", "b"]) == [[3.0, 0.0], [0.0, 2.0]]


def test_embeddings_dimension_and_zero_checks():
    bad = SimpleNamespace(embeddings=SimpleNamespace(create=lambda **_: SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0, 0])])) )
    with pytest.raises(ValueError, match="нулевой"):
        embed_texts(bad, "m", ["a"])


def test_index_vector_alignment(tmp_path):
    p = tmp_path / "index.json"
    p.write_text(json.dumps([row("A", [1, 0])]), encoding="utf-8")
    assert load_index(p)[0]["id"] == "A"


def test_rag_context_has_ids_and_sources():
    assert "[A]" in format_context([row()]) and "Источник: source" in format_context([row()])


def test_llm_calls_are_independent():
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(output_text="answer")
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    answer_pair(client, "model", "question", [row()])
    assert len(calls) == 2
    assert "[A]" in calls[0]["input"]
    assert calls[1]["input"] == "question"
    assert "previous_response_id" not in calls[1]
    assert calls[0]["instructions"] == calls[1]["instructions"]


def test_empty_corpus_file_and_vector_dimension_errors(tmp_path):
    p = tmp_path / "index.json"
    p.write_text("[]", encoding="utf-8")
    assert load_index(p) == []
    p.write_text(json.dumps([row("A", [1]), row("B", [1, 2])]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_index(p)


def test_api_errors_propagate_without_fake_vectors():
    def fail(**_):
        raise RuntimeError("server unavailable")
    client = SimpleNamespace(embeddings=SimpleNamespace(create=fail))
    with pytest.raises(RuntimeError, match="server unavailable"):
        embed_texts(client, "m", ["a"])

