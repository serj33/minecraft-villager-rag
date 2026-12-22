import json

from villager_rag.clients import create_clients
from villager_rag.config import load_settings
from villager_rag.experiment import run_experiments
from villager_rag.index import load_index


def main() -> None:
    settings = load_settings()
    llm, embed = create_clients(settings)
    results = run_experiments("experiments.json", load_index("index.json"), embed, llm, settings.embedding_model, settings.llm_model, settings.query_prefix)
    with open("experiment_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
    print("Результаты записаны в experiment_results.json")


if __name__ == "__main__":
    main()
