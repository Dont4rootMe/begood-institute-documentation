"""Собрать воспроизводимый train_defects.json из размеченного XLSX.

Пример:
    python scripts/build_defect_scopes.py \
      --dataset data/dataset/dataset.xlsx --split train
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from openpyxl import load_workbook

REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cell(value: object) -> str:
    return "" if value is None else str(value).strip()


def build(dataset: Path, dictionary_path: Path, split: str) -> dict[str, object]:
    dictionary_raw = json.loads(dictionary_path.read_text("utf-8"))
    label_to_code = {
        str(item["label"]): str(item["code"]) for item in dictionary_raw["defects"]
    }
    legal_codes = set(label_to_code.values())

    sheet = load_workbook(dataset, data_only=True, read_only=True)["Датасет"]
    rows = sheet.iter_rows(values_only=True)
    header = [cell(value) for value in next(rows)]
    by_name = {name: index for index, name in enumerate(header)}
    if "split" not in by_name or "Дефекты (эталон)" not in by_name:
        raise RuntimeError("В датасете нет колонок split / Дефекты (эталон)")

    frequencies: Counter[str] = Counter()
    unknown_labels: set[str] = set()
    row_count = 0
    for row in rows:
        if cell(row[by_name["split"]]) != split:
            continue
        row_count += 1
        raw = cell(row[by_name["Дефекты (эталон)"]])
        if not raw or raw.startswith("Дефекты не выявлены"):
            continue
        for label in (line.strip() for line in raw.splitlines() if line.strip()):
            code = label_to_code.get(label)
            if code is None:
                unknown_labels.add(label)
            else:
                frequencies[code] += 1

    unknown_codes = set(frequencies) - legal_codes
    if unknown_labels or unknown_codes:
        raise RuntimeError(
            "Train содержит элементы вне словаря: "
            f"labels={sorted(unknown_labels)}, codes={sorted(unknown_codes)}"
        )
    return {
        "schema_version": 1,
        "scope": "train_defects",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(dataset.relative_to(REPO_ROOT)),
            "sha256": sha256(dataset),
            "split": split,
            "rows": row_count,
        },
        "dictionary": {
            "path": str(dictionary_path.relative_to(REPO_ROOT)),
            "sha256": sha256(dictionary_path),
            "schema_version": dictionary_raw.get("schema_version"),
        },
        "codes": sorted(frequencies),
        "frequencies": dict(sorted(frequencies.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data/dataset/dataset.xlsx")
    parser.add_argument("--dictionary", type=Path, default=REPO_ROOT / "data/dictionary.json")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "data/knowledge/defect_scopes/train_defects.json",
    )
    args = parser.parse_args()
    payload = build(args.dataset.resolve(), args.dictionary.resolve(), args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    print(f"{args.out}: {len(payload['codes'])} codes, {payload['source']['rows']} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
