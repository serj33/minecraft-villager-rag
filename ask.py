from villager_rag.clients import create_clients
from villager_rag.config import load_settings
from villager_rag.embeddings import embed_texts
from villager_rag.generation import answer_pair
from villager_rag.index import load_index
from villager_rag.search import search


def main() -> None:
    settings = load_settings()
    llm, embed_client = create_clients(settings)
    records = load_index("index.json")
    question = input("Вопрос: ").strip()
    if not question:
        raise SystemExit("Вопрос не должен быть пустым")
    if not records:
        raise SystemExit("Индекс пуст")
    vector = embed_texts(embed_client, settings.embedding_model, [settings.query_prefix + question])[0]
    hits = search(vector, records)
    for hit in hits:
        print(f"\n[{hit['id']}] score={hit['score']:.3f}\nИсточник: {hit['source']} — {hit['section']}\n{hit['text']}")
    print("\nЗапрос с RAG:\n", question)
    answers = answer_pair(llm, settings.llm_model, question, hits)
    print("\nС RAG:\n" + answers["rag"] + "\n\nБез RAG:\n" + answers["without_rag"])


if __name__ == "__main__":
    main()
