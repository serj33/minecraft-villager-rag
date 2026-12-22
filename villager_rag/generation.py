from typing import Any

INSTRUCTIONS = "Ты отвечаешь по-русски. Будь точен. При наличии контекста используй только его, ссылайся на ID фрагментов. Если контекст не содержит ответа, прямо укажи, каких сведений не хватает. Не выдавай догадки за факты."


def format_context(hits: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"[{h['id']}] Источник: {h['source']} — {h['section']}\n{h['text']}" for h in hits)


def _text(response: Any) -> str:
    value = getattr(response, "output_text", None)
    if value:
        return value
    raise ValueError("Сервер не вернул output_text; проверьте совместимость Responses API")


def answer_pair(client: Any, model: str, question: str, hits: list[dict[str, Any]]) -> dict[str, str]:
    with_context = f"Контекст:\n{format_context(hits)}\n\nВопрос: {question}"
    rag = client.responses.create(model=model, instructions=INSTRUCTIONS, input=with_context, temperature=0)
    # Второй запрос получает только исходный вопрос и не передаёт response id или историю.
    plain = client.responses.create(model=model, instructions=INSTRUCTIONS, input=question, temperature=0)
    return {"rag": _text(rag), "without_rag": _text(plain)}
