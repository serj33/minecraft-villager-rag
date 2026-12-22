from villager_rag.clients import create_clients
from villager_rag.config import load_settings
from villager_rag.index import build_index


def main() -> None:
    settings = load_settings()
    _, client = create_clients(settings)
    records = build_index("corpus.json", "index.json", client, settings.embedding_model, settings.document_prefix)
    print(f"Индекс сохранён: {len(records)} фрагментов, размерность {len(records[0]['embedding']) if records else 0}")


if __name__ == "__main__":
    main()
