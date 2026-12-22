import json
from pathlib import Path
from typing import Any

from .generation import answer_pair
from .search import search
from .embeddings import embed_texts


def run_experiments(scenarios_path: str | Path, records: list[dict[str, Any]], embed_client: Any, llm_client: Any, embedding_model: str, llm_model: str, query_prefix: str = "") -> list[dict[str, Any]]:
    scenarios = json.loads(Path(scenarios_path).read_text(encoding="utf-8"))
    output = []
    for item in scenarios:
        vector = embed_texts(embed_client, embedding_model, [query_prefix + item["question"]])[0]
        hits = search(vector, records)
        result = {**item, "hits": [{k: h[k] for k in ("id", "score", "source", "section", "text")} for h in hits]}
        try:
            result["answers"] = answer_pair(llm_client, llm_model, item["question"], hits)
            result["status"] = "completed"
        except Exception as exc:
            result["status"] = "failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
        output.append(result)
    return output
