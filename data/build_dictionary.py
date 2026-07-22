"""Generate `data/dictionary.json` from the customer's `data/dataset/reference.xlsx`.

    uv run python data/build_dictionary.py

Run it after any change to reference.xlsx; do not edit dictionary.json by hand. The
formulations are copied CHARACTER FOR CHARACTER — they are compared verbatim against the
customer's labelling, so a stray space or a "corrected" typo silently costs real matches.
Generating instead of hand-typing is the only way to be sure, and it is why the two
known discrepancies below are declared in code, where they can carry an explanation,
rather than quietly typed into the JSON.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data" / "dataset" / "reference.xlsx"
OUT = ROOT / "data" / "dictionary.json"

# Stable latin ids for the seven criteria. The reference identifies a criterion by its
# Russian label and by the customer's code (101-112); the product needs a token that is
# safe in JSON keys, URLs and Python identifiers, so we keep all three.
CRITERION_ID: dict[str, str] = {
    "Лекарственные средства": "medications",
    "Основной диагноз": "main_diagnosis",
    "Осмотр": "examination",
    "Анамнез текущего заболевания": "anamnesis",
    "Лабораторные исследования": "lab",
    "Инструментальные исследования": "instrumental",
    "Жалобы": "complaints",
}

# Present in the labelled dataset (54 rows of train) but absent from the reference
# справочник the customer shipped alongside it. Both are жёлтый — proven by every one of
# those 54 rows carrying статус «жёлтый» for Лекарственные средства.
DATASET_ONLY: list[tuple[str, str, str]] = [
    (
        "DS01",
        "Лекарственные средства",
        "Лекарственные средства: Продолжительность курса указана не для всех препаратов.",
    ),
    (
        "DS02",
        "Лекарственные средства",
        "Лекарственные средства: Кратность приёма указана некорректно/не указана "
        "для части препаратов.",
    ),
]


def cell(value: object) -> str:
    return "" if value is None else str(value).strip()


def main() -> None:
    book = load_workbook(REFERENCE, data_only=True)

    # --- criteria ---
    rows = list(book["Критерии и веса"].iter_rows(values_only=True))[1:]
    criteria = []
    for code, label, weight in rows:
        label = cell(label)
        if label == "ИТОГО" or not label:
            continue
        criteria.append(
            {
                "id": CRITERION_ID[label],
                "code": cell(code),
                "label": label,
                "weight": int(weight),
            }
        )
    # Descending weight is the display order; ties keep the reference's own sequence.
    criteria.sort(key=lambda c: -c["weight"])
    for position, criterion in enumerate(criteria, start=1):
        criterion["order"] = position
    criteria = [
        OrderedDict(
            (key, criterion[key]) for key in ("id", "code", "label", "weight", "order")
        )
        for criterion in criteria
    ]

    total = sum(c["weight"] for c in criteria)
    assert total == 100, f"weights sum to {total}, expected 100"
    assert len(criteria) == 7, f"{len(criteria)} criteria, expected 7"

    # --- defects ---
    defects = []
    for number, criterion, formulation, severity in list(
        book["Словарь дефектов"].iter_rows(values_only=True)
    )[1:]:
        formulation = cell(formulation)
        if not formulation:
            continue
        defects.append(
            OrderedDict(
                [
                    ("code", f"D{int(number):02d}"),
                    ("criterion_id", CRITERION_ID[cell(criterion)]),
                    ("severity", cell(severity)),
                    ("label", formulation),
                    ("source", "reference"),
                ]
            )
        )
    assert len(defects) == 62, f"{len(defects)} reference defects, expected 62"

    for code, criterion, formulation in DATASET_ONLY:
        defects.append(
            OrderedDict(
                [
                    ("code", code),
                    ("criterion_id", CRITERION_ID[criterion]),
                    ("severity", "жёлтый"),
                    ("label", formulation),
                    ("source", "dataset_only"),
                ]
            )
        )

    labels = [d["label"] for d in defects]
    assert len(set(labels)) == len(labels), "duplicate formulations"

    document = OrderedDict(
        [
            ("schema_version", 1),
            (
                "_note",
                "СГЕНЕРИРОВАНО скриптом data/build_dictionary.py из "
                "data/dataset/reference.xlsx — не редактировать вручную, правка будет "
                "затёрта при следующей генерации. Формулировки дефектов сравниваются с "
                "эталонной разметкой ПОСИМВОЛЬНО, поэтому любая правка строки (включая "
                "отсутствующий пробел после двоеточия в D62) ломает сравнение.",
            ),
            (
                "_note_dataset_only",
                "Две формулировки с source=dataset_only встречаются в размеченном "
                "датасете (54 строки train), но ОТСУТСТВУЮТ в справочнике "
                "reference.xlsx, который заказчик выдал вместе с ним. Это расхождение "
                "двух выданных заказчиком файлов; вопрос заказчику открыт. Тяжесть "
                "«жёлтый» установлена по данным: во всех 54 строках статус критерия "
                "«Лекарственные средства» — жёлтый. Без этих двух записей движок не "
                "может воспроизвести эталон.",
            ),
            (
                "_note_bands",
                "Диапазоны заданы ровно так, как в ТЗ: 88-100 / 60-87 / 0-58. Балл 59 "
                "НЕ ПОКРЫТ ни одним диапазоном и при этом достижим (например, "
                "«Лекарственные средства» красный -35 и «Осмотр» жёлтый -6 дают ровно "
                "59). Вопрос заказчику не задан. Диапазоны держим данными: когда "
                "ответ придёт, правка — одно число в этом файле, без изменений в коде.",
            ),
            ("criteria", criteria),
            (
                "statuses",
                [
                    OrderedDict([("id", "зелёный"), ("label", "Зелёный")]),
                    OrderedDict([("id", "жёлтый"), ("label", "Жёлтый")]),
                    OrderedDict([("id", "красный"), ("label", "Красный")]),
                ],
            ),
            (
                "bands",
                [
                    OrderedDict(
                        [("id", "good"), ("label", "хороший"), ("min", 88), ("max", 100)]
                    ),
                    OrderedDict(
                        [("id", "medium"), ("label", "средний"), ("min", 60), ("max", 87)]
                    ),
                    OrderedDict(
                        [("id", "poor"), ("label", "плохой"), ("min", 0), ("max", 58)]
                    ),
                ],
            ),
            ("defects", defects),
        ]
    )

    OUT.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{OUT}: {len(criteria)} criteria, {len(defects)} defects")
    by_severity = {"жёлтый": 0, "красный": 0}
    for defect in defects:
        by_severity[defect["severity"]] += 1
    print("  severity:", by_severity)
    print("  D62 label:", repr(defects[61]["label"][:20]))


if __name__ == "__main__":
    main()
