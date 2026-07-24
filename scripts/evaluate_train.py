"""Сквозной замер движка продукта на размеченной части датасета.

Считает ровно то, что требует §11 ТЗ: точность детекции дефектов, долю верных статусов
критериев, отклонение итогового балла. Гоняет ПРОДУКТОВЫЙ путь целиком — движок,
`scoring`, словарь, — а не research-модули, поэтому расхождение с research-цифрами
означает ошибку портирования, а не другую методику.

    uv run python scripts/evaluate_train.py [--limit N] [--per-detector]

Датасет не входит в поставку кода; при его отсутствии скрипт объясняет это и выходит.
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from protocol_quality.contracts import ProtocolDoc  # noqa: E402
from protocol_quality.dictionary import load_dictionary  # noqa: E402
from protocol_quality import registry  # noqa: E402
from protocol_quality.light.engine import StubLightEngine  # noqa: E402
from protocol_quality.scoring import resolve_band, score_criteria  # noqa: E402

DATASET = REPO_ROOT / "data" / "dataset" / "dataset.xlsx"

#: Столбец датасета -> id поля формы. Ровно семь разделов, которые движок читает.
SECTION_FIELDS = {
    "Жалобы": "complaints",
    "Анамнез текущего заболевания": "anamnesis",
    "Осмотр": "examination",
    "Основной диагноз": "main_diagnosis",
    "Лабораторные исследования": "lab",
    "Инструментальные исследования": "instrumental",
    "Лекарственные средства": "medications",
}
META_FIELDS = {"Пол": "sex", "Возраст": "age", "МКБ10": "icd10"}


def cell(value: object) -> str:
    return "" if value is None else str(value).strip()


def rows(split: str = "train") -> Iterator[dict[str, str]]:
    from openpyxl import load_workbook

    sheet = load_workbook(DATASET, data_only=True, read_only=True)["Датасет"]
    grid = sheet.iter_rows(values_only=True)
    header = [cell(c) for c in next(grid)]
    for raw in grid:
        record = {header[i]: cell(v) for i, v in enumerate(raw) if i < len(header)}
        if record.get("split") == split:
            yield record


def parse_statuses(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" in line:
            name, _, status = line.rpartition(":")
            out[name.strip()] = status.strip()
    return out


def parse_defects(raw: str) -> set[str]:
    if not raw or raw.startswith("Дефекты не выявлены"):
        return set()
    return {line.strip() for line in raw.splitlines() if line.strip()}


def to_doc(record: dict[str, str]) -> ProtocolDoc:
    values: dict[str, Any] = {
        field: record.get(column, "") for column, field in SECTION_FIELDS.items()
    }
    values.update({f: record.get(c, "") for c, f in META_FIELDS.items()})
    stamp = "2026-07-22T00:00:00Z"
    return ProtocolDoc(
        id=record.get("№", "?"),
        title=record.get("№", "?"),
        created_at=stamp,
        updated_at=stamp,
        values=values,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="взять первые N протоколов")
    parser.add_argument("--per-detector", action="store_true", help="разбивка по детекторам")
    parser.add_argument("--split", default="train", help="какой сплит мерить: train | test | reference")
    args = parser.parse_args()

    if not DATASET.exists():
        print(f"Датасет не найден: {DATASET}", file=sys.stderr)
        print("Он не входит в поставку кода. Положите файл и повторите.", file=sys.stderr)
        return 2

    with warnings.catch_warnings():
        # Разрыв на 59 баллах известен и предупреждает при каждой загрузке словаря.
        warnings.simplefilter("ignore", RuntimeWarning)
        dictionary = load_dictionary(REPO_ROOT / "data" / "dictionary.json")

    # По КОДУ, а не по формулировке: движок выдаёт `Defect.code`, а сравнивать с эталоном
    # надо каноническую строку словаря. Ключ и то, чем ищут, обязаны совпадать.
    by_code = {d.code: d for d in dictionary.defects}
    # Движок берётся из реестра по BEGOOD_LIGHT_ENGINE, а не хардкодится, чтобы можно
    # было мерить композиты (light-plus = master + модули 1-2) той же командой.
    engine = registry.resolve_engine("light")
    _ = StubLightEngine  # оставлено для явности базовой линии

    records = list(rows(args.split))
    if args.limit:
        records = records[: args.limit]

    tp = fp = fn = 0
    status_ok = status_total = 0
    perfect = 0
    score_errors: list[int] = []
    level_ok = 0
    per_criterion: dict[str, list[int]] = {}
    per_detector: Counter[str] = Counter()
    false_by_formulation: Counter[str] = Counter()
    missed_by_formulation: Counter[str] = Counter()

    for record in records:
        doc = to_doc(record)
        found = engine.analyze(doc, dictionary)

        predicted = {by_code[d.code].label for d in found if d.code in by_code}
        # Дефект, чей код движок выдумал, засчитать нельзя — словарь закрытый. Такие
        # попадают в множество под своим кодом и гарантированно дают FP: это сигнал об
        # ошибке движка, а не повод его пожалеть.
        unknown = {d.code for d in found if d.code not in by_code}
        predicted |= {f"<НЕИЗВЕСТНЫЙ КОД {code}>" for code in unknown}
        expected = parse_defects(record.get("Дефекты (эталон)", ""))

        hit = predicted & expected
        tp += len(hit)
        fp += len(predicted - expected)
        fn += len(expected - predicted)
        for miss in expected - predicted:
            missed_by_formulation[miss] += 1
        for wrong in predicted - expected:
            false_by_formulation[wrong] += 1

        for defect in found:
            per_detector[defect.criterion_id] += 1

        criteria, total = None, None
        results = score_criteria(found, dictionary)
        total = sum(r.earned for r in results)
        band = resolve_band(total, dictionary)

        truth_statuses = parse_statuses(record.get("Статусы (эталон)", ""))
        matched = 0
        for result in results:
            truth = truth_statuses.get(result.label)
            if truth is None:
                continue
            status_total += 1
            bucket = per_criterion.setdefault(result.label, [0, 0])
            bucket[1] += 1
            if truth == result.status:
                status_ok += 1
                matched += 1
                bucket[0] += 1
        if matched == len(truth_statuses) and truth_statuses:
            perfect += 1

        truth_score = record.get("Балл СКК", "")
        if re.fullmatch(r"\d+(\.\d+)?", truth_score):
            score_errors.append(abs(total - int(float(truth_score))))
            truth_level = record.get("Оценка СКК", "")
            level = next((b.label for b in dictionary.bands if b.id == band), "")
            level_ok += int(level == truth_level)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    print("=" * 78)
    print(f"СКВОЗНОЙ ЗАМЕР §11 — движок продукта, train={len(records)}")
    print("=" * 78)
    print(f"  F1 по дефектам      {f1:.3f}   (P={precision:.3f}  R={recall:.3f})")
    print(f"  TP / FP / FN        {tp} / {fp} / {fn}")
    print(f"  верных статусов     {status_ok}/{status_total} = {status_ok / status_total:.3f}")
    print(f"  все 7 верны         {perfect}/{len(records)} = {perfect / len(records):.3f}")
    if score_errors:
        mae = sum(score_errors) / len(score_errors)
        print(f"  MAE балла           {mae:.1f}   (медиана {sorted(score_errors)[len(score_errors) // 2]})")
        print(f"  верных уровней      {level_ok}/{len(score_errors)} = {level_ok / len(score_errors):.3f}")

    print("\nПО КРИТЕРИЯМ (доля верных статусов)")
    for criterion in dictionary.criteria:
        ok, total_c = per_criterion.get(criterion.label, [0, 0])
        if total_c:
            print(f"  {criterion.label:32} вес {criterion.weight:>2}   {ok}/{total_c} = {ok / total_c:.3f}")

    if args.per_detector:
        print("\nВЫДАНО ДЕФЕКТОВ ПО КРИТЕРИЯМ")
        for criterion_id, count in per_detector.most_common():
            print(f"  {criterion_id:22} {count}")
        print("\nТОП ЛОЖНЫХ")
        for formulation, count in false_by_formulation.most_common(8):
            print(f"  ×{count:<4} {formulation[:88]}")
        print("\nТОП ПРОПУЩЕННЫХ")
        for formulation, count in missed_by_formulation.most_common(8):
            print(f"  ×{count:<4} {formulation[:88]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
