from openai import OpenAI

from .config import Settings


def create_clients(settings: Settings) -> tuple[OpenAI, OpenAI]:
    """Возвращает отдельные клиенты: LLM и embeddings могут жить на разных серверах."""
    llm = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
    embeddings = OpenAI(api_key=settings.llm_api_key, base_url=settings.embedding_base_url)
    return llm, embeddings
