import numpy as np
from typing import Any


def cosine_similarity(a: Any, b: Any) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("Нужны одномерные векторы одинаковой длины")
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        raise ValueError("Сходство с нулевым вектором не определено")
    return float(np.dot(a, b) / (na * nb))


def search(query_vector: list[float], records: list[dict[str, Any]], top_k: int = 3) -> list[dict[str, Any]]:
    if not records:
        return []
    scored = [{**record, "score": cosine_similarity(query_vector, record["embedding"])} for record in records]
    return sorted(scored, key=lambda row: row["score"], reverse=True)[:top_k]
