from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    embedding_base_url: str
    embedding_model: str
    query_prefix: str = ""
    document_prefix: str = ""


def load_settings(env_file: str | Path | None = None) -> Settings:
    load_dotenv(dotenv_path=env_file, override=False)
    names = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL")
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        raise ValueError("Не заданы обязательные переменные: " + ", ".join(missing))
    return Settings(*(os.environ[name] for name in names), os.getenv("QUERY_PREFIX", ""), os.getenv("DOCUMENT_PREFIX", ""))
