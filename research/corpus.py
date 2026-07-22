"""Loading the labelled corpus for presence R&D.

One module, so every experiment in `research/` measures the same thing on the same rows
and two numbers in two scripts are comparable. Nothing here knows about detection — it
only turns the shipped .xlsx into typed records plus the ground truth for the question
"is this section filled or empty/absent?".

THE TARGET. Section presence is exactly seven dictionary formulations, one per criterion,
all of them красный. That is the whole MVP the ТЗ asks to start from, and it is a clean
binary problem per criterion, which is why it can be measured honestly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal

from openpyxl import load_workbook

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "data" / "dataset" / "dataset.xlsx"
REFERENCE_PATH = REPO_ROOT / "data" / "dataset" / "reference.xlsx"

Split = Literal["train", "test", "reference"]
Severity = Literal["жёлтый", "красный"]
Status = Literal["зелёный", "жёлтый", "красный"]

#: Criterion -> the dataset column holding its text. Order is the dictionary's own
#: (by weight, descending), so every report reads in the same order.
CRITERION_FIELD: dict[str, str] = {
    "Лекарственные средства": "Лекарственные средства",
    "Основной диагноз": "Основной диагноз",
    "Осмотр": "Осмотр",
    "Анамнез текущего заболевания": "Анамнез текущего заболевания",
    "Лабораторные исследования": "Лабораторные исследования",
    "Инструментальные исследования": "Инструментальные исследования",
    "Жалобы": "Жалобы",
}

CRITERIA: tuple[str, ...] = tuple(CRITERION_FIELD)

WEIGHTS: dict[str, int] = {
    "Лекарственные средства": 35,
    "Основной диагноз": 28,
    "Осмотр": 11,
    "Анамнез текущего заболевания": 8,
    "Лабораторные исследования": 7,
    "Инструментальные исследования": 7,
    "Жалобы": 4,
}

#: The "section is empty/absent" defect for each criterion — the R&D target.
#: Every one is красный, so a hit costs the criterion its full weight.
PRESENCE_DEFECT: dict[str, str] = {
    "Жалобы": "Жалобы: Не собраны жалобы.",
    "Анамнез текущего заболевания": (
        "Анамнез текущего заболевания: Не собран анамнез заболевания."
    ),
    "Осмотр": "Осмотр: Осмотр не проведен.",
    "Основной диагноз": "Основной диагноз: Основной диагноз не установлен.",
    "Лабораторные исследования": (
        "Лабораторные исследования: Не назначены необходимые лабораторные исследования."
    ),
    "Инструментальные исследования": (
        "Инструментальные исследования: Не назначены необходимые инструментальные "
        "исследования."
    ),
    "Лекарственные средства": "Лекарственные средства: Не назначена терапия.",
}

NO_DEFECTS_MARKER = "Дефекты не выявлены"
#: test and reference rows carry this instead of labels.
HIDDEN_MARKERS = ("— скрыто", "— требует экспертной сверки")


@dataclass(frozen=True)
class Protocol:
    """One row of the dataset."""

    number: str
    split: Split
    source: str
    sex: str
    age: int | None
    icd10: str
    sections: dict[str, str]
    #: Empty for test/reference, whose labels are withheld.
    defects: tuple[str, ...] = ()
    statuses: dict[str, Status] = field(default_factory=dict)
    score: int | None = None
    level: str = ""

    @property
    def labelled(self) -> bool:
        return bool(self.statuses)

    def text(self, criterion: str) -> str:
        return self.sections.get(CRITERION_FIELD[criterion], "")

    def is_absent(self, criterion: str) -> bool:
        """Ground truth: does the reference labelling call this section absent?"""
        return PRESENCE_DEFECT[criterion] in self.defects


def _cell(value: object) -> str:
    return "" if value is None else str(value).strip()


def _parse_statuses(raw: str) -> dict[str, Status]:
    out: dict[str, Status] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        name, _, status = line.rpartition(":")
        name, status = name.strip(), status.strip()
        if name in WEIGHTS and status in ("зелёный", "жёлтый", "красный"):
            out[name] = status  # type: ignore[assignment]
    return out


def _parse_defects(raw: str) -> tuple[str, ...]:
    if not raw or raw.startswith(NO_DEFECTS_MARKER):
        return ()
    if any(raw.startswith(marker) for marker in HIDDEN_MARKERS):
        return ()
    return tuple(line.strip() for line in raw.splitlines() if line.strip())


def load_protocols(path: Path = DATASET_PATH) -> list[Protocol]:
    """Every row of the shipped dataset, typed."""
    rows = list(
        load_workbook(path, data_only=True, read_only=True)["Датасет"].iter_rows(
            values_only=True
        )
    )
    header = [_cell(c) for c in rows[0]]
    index = {name: i for i, name in enumerate(header)}

    protocols: list[Protocol] = []
    for row in rows[1:]:
        if not any(c is not None and _cell(c) for c in row):
            continue

        def get(column: str) -> str:
            position = index.get(column)
            return "" if position is None else _cell(row[position])

        raw_statuses = get("Статусы (эталон)")
        hidden = any(raw_statuses.startswith(m) for m in HIDDEN_MARKERS)
        age = get("Возраст")
        score = get("Балл СКК")

        protocols.append(
            Protocol(
                number=get("№"),
                split=get("split"),  # type: ignore[arg-type]
                source=get("Источник"),
                sex=get("Пол"),
                age=int(float(age)) if re.fullmatch(r"\d+(\.\d+)?", age) else None,
                icd10=get("МКБ10"),
                sections={column: get(column) for column in CRITERION_FIELD.values()},
                defects=_parse_defects(get("Дефекты (эталон)")),
                statuses={} if hidden else _parse_statuses(raw_statuses),
                score=int(float(score)) if re.fullmatch(r"\d+(\.\d+)?", score) else None,
                level=get("Оценка СКК"),
            )
        )
    return protocols


def train(protocols: list[Protocol] | None = None) -> list[Protocol]:
    """The 420 labelled rows — the only ones any metric may be computed on."""
    return [p for p in (protocols or load_protocols()) if p.split == "train"]


def load_dictionary(path: Path = REFERENCE_PATH) -> dict[str, tuple[str, Severity]]:
    """The closed vocabulary: formulation -> (criterion, severity)."""
    sheet = load_workbook(path, data_only=True)["Словарь дефектов"]
    out: dict[str, tuple[str, Severity]] = {}
    for row in list(sheet.iter_rows(values_only=True))[1:]:
        formulation = _cell(row[2])
        if formulation:
            out[formulation] = (_cell(row[1]), _cell(row[3]))  # type: ignore[assignment]
    return out


def folds(items: list[Protocol], k: int = 5) -> Iterator[tuple[list[Protocol], list[Protocol]]]:
    """Deterministic k-fold split by position.

    Rows are ordered by protocol number, and quality is not sorted, so striding gives
    balanced folds without a shuffle — and without a seed to get wrong. Every experiment
    that reports a number must report it on held-out folds, or it is reporting how well
    it memorised the rules it was written from.
    """
    for fold in range(k):
        held_out = [p for i, p in enumerate(items) if i % k == fold]
        rest = [p for i, p in enumerate(items) if i % k != fold]
        yield rest, held_out
