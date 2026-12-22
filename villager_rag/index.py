from pathlib import Path
from typing import Any

from .corpus import load_corpus, save_json, validate_records
from .embeddings import embed_texts


def build_index(corpus_path: str | Path, index_path: str | Path, client: Any, model: str, prefix: str = "") -> list[dict[str, Any]]:
    records = load_corpus(corpus_path)
    vectors = embed_texts(client, model, [prefix + row["text"] for row in records])
    result = [{**row, "embedding": vector} for row, vector in zip(records, vectors, strict=True)]
    save_json(result, index_path)
    return result


def load_index(path: str | Path) -> list[dict[str, Any]]:
    import json

    records = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_records(records)
    dimensions = {len(r.get("embedding", [])) for r in records}
    if records and (len(dimensions) != 1 or 0 in dimensions):
        raise ValueError("Векторы индекса имеют разные или пустые размерности")
    if any(not any(r["embedding"]) for r in records):
        raise ValueError("Индекс содержит нулевой вектор")
    return records
