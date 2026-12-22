import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {"id", "text", "source", "section"}


def validate_records(records: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for pos, record in enumerate(records):
        if not isinstance(record, dict) or not REQUIRED_FIELDS <= record.keys():
            raise ValueError(f"Фрагмент {pos}: нужны поля {sorted(REQUIRED_FIELDS)}")
        if not all(isinstance(record[k], str) and record[k].strip() for k in REQUIRED_FIELDS):
            raise ValueError(f"Фрагмент {pos}: поля должны быть непустыми строками")
        if record["id"] in seen:
            raise ValueError(f"Повторяется id {record['id']}")
        seen.add(record["id"])


def load_corpus(path: str | Path) -> list[dict[str, Any]]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Корпус должен быть JSON-списком")
    validate_records(records)
    return records


def save_json(records: list[dict[str, Any]], path: str | Path) -> None:
    Path(path).write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
