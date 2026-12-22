from typing import Any


def embed_texts(client: Any, model: str, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    response = client.embeddings.create(model=model, input=texts, encoding_format="float")
    ordered = sorted(response.data, key=lambda item: item.index)
    if len(ordered) != len(texts) or [item.index for item in ordered] != list(range(len(texts))):
        raise ValueError("API вернул неполный или некорректный набор индексов embeddings")
    vectors = [list(map(float, item.embedding)) for item in ordered]
    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) != 1 or not dimensions or 0 in dimensions:
        raise ValueError("Размерности embeddings не совпадают или пусты")
    if any(not any(vector) for vector in vectors):
        raise ValueError("API вернул нулевой embedding")
    return vectors
