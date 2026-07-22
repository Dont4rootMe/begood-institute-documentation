"""Замер тяжёлого уровня на настоящей задаче ТЗ.

Меряет то же, что `evaluate_train.py`, но с включённой LLM: выбор дефектов из ЗАКРЫТОГО
словаря на 64 формулировки, метрики §11. Не подтипы, не бинарные подзадачи — та задача,
которую ставит заказчик.

Три режима, чтобы вклад был виден отдельно:
    --tier light   только правила (базовая линия)
    --tier heavy   только LLM
    --tier both    объединение (то, что пойдёт в прод)

    uv run python scripts/evaluate_heavy.py --tier both --limit 40

ВНИМАНИЕ: полный прогон по 420 протоколам — семь запросов на протокол по ~4 с, то есть
около трёх часов. Для итерации бери --limit.
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from protocol_quality.contracts import ProtocolDoc  # noqa: E402
from protocol_quality.dictionary import load_dictionary  # noqa: E402
from protocol_quality.heavy import llm_client, llm_engine  # noqa: E402
from protocol_quality.light.engine import StubLightEngine  # noqa: E402
from protocol_quality.light import presence  # noqa: E402
from protocol_quality.scoring import resolve_band, score_criteria  # noqa: E402

DATASET = REPO_ROOT / "data" / "dataset" / "dataset.xlsx"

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


def rows() -> Iterator[dict[str, str]]:
    from openpyxl import load_workbook

    sheet = load_workbook(DATASET, data_only=True, read_only=True)["Датасет"]
    grid = sheet.iter_rows(values_only=True)
    header = [cell(c) for c in next(grid)]
    for raw in grid:
        record = {header[i]: cell(v) for i, v in enumerate(raw) if i < len(header)}
        if record.get("split") == "train":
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
    values: dict[str, Any] = {f: record.get(c, "") for c, f in SECTION_FIELDS.items()}
    values.update({f: record.get(c, "") for c, f in META_FIELDS.items()})
    stamp = "2026-07-22T00:00:00Z"
    return ProtocolDoc(id=record.get("№", "?"), title=record.get("№", "?"),
                       created_at=stamp, updated_at=stamp, values=values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tier", choices=("light", "heavy", "both"), default="both")
    parser.add_argument("--model", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if not DATASET.exists():
        print(f"Датасет не найден: {DATASET}", file=sys.stderr)
        return 2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dictionary = load_dictionary(REPO_ROOT / "data" / "dictionary.json")

    by_code = {d.code: d for d in dictionary.defects}
    records = list(rows())
    if args.limit:
        records = records[: args.limit]

    light = StubLightEngine()
    heavy = llm_engine.LlmHeavyEngine(
        model=args.model,
        is_absent=lambda cid, text: presence.detect_absence(cid, text).absent,
    )

    tp = fp = fn = 0
    status_ok = status_total = 0
    score_errors: list[int] = []
    level_ok = 0
    per_source: Counter[str] = Counter()
    unseen_hits: Counter[str] = Counter()
    seen_in_train: set[str] = set()
    for record in records:
        seen_in_train |= parse_defects(record.get("Дефекты (эталон)", ""))

    started = time.perf_counter()
    session = llm_client.session(model=args.model) if args.tier in ("heavy", "both") else None
    client = session.__enter__() if session else None
    try:
        for i, record in enumerate(records, 1):
            doc = to_doc(record)
            found = []
            if args.tier in ("light", "both"):
                got = light.analyze(doc, dictionary)
                found += got
                per_source["light"] += len(got)
            if args.tier in ("heavy", "both"):
                got = heavy.analyze_with_client(doc, dictionary, client)
                found += got
                per_source["heavy"] += len(got)

            # Дубликат кода от двух уровней — один дефект, не два.
            unique = {d.code: d for d in found}
            predicted = {by_code[c].label for c in unique if c in by_code}
            expected = parse_defects(record.get("Дефекты (эталон)", ""))

            tp += len(predicted & expected)
            fp += len(predicted - expected)
            fn += len(expected - predicted)
            for label in predicted & expected:
                if label not in seen_in_train:
                    unseen_hits[label] += 1

            results = score_criteria(list(unique.values()), dictionary)
            total = sum(r.earned for r in results)
            band = resolve_band(total, dictionary)

            truth_statuses = parse_statuses(record.get("Статусы (эталон)", ""))
            for result in results:
                truth = truth_statuses.get(result.label)
                if truth is None:
                    continue
                status_total += 1
                status_ok += int(truth == result.status)

            truth_score = record.get("Балл СКК", "")
            if re.fullmatch(r"\d+(\.\d+)?", truth_score):
                score_errors.append(abs(total - int(float(truth_score))))
                level = next((b.label for b in dictionary.bands if b.id == band), "")
                level_ok += int(level == record.get("Оценка СКК", ""))

            if not args.quiet and i % 5 == 0:
                print(f"  ...{i}/{len(records)}  {time.perf_counter()-started:.0f} с", flush=True)
    finally:
        if session:
            session.__exit__(None, None, None)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    print("=" * 78)
    print(f"§11 — уровень «{args.tier}», протоколов {len(records)}, модель "
          f"{args.model or llm_client.heavy_model() if args.tier != 'light' else '—'}")
    print("=" * 78)
    print(f"  F1 по дефектам      {f1:.3f}   (P={precision:.3f}  R={recall:.3f})")
    print(f"  TP / FP / FN        {tp} / {fp} / {fn}")
    if status_total:
        print(f"  верных статусов     {status_ok}/{status_total} = {status_ok/status_total:.3f}")
    if score_errors:
        print(f"  MAE балла           {sum(score_errors)/len(score_errors):.1f}"
              f"   (медиана {statistics.median(score_errors):.0f})")
        print(f"  верных уровней      {level_ok}/{len(score_errors)} = {level_ok/len(score_errors):.3f}")
    print(f"  выдано дефектов     {dict(per_source)}")
    print(f"  время               {time.perf_counter()-started:.0f} с "
          f"({(time.perf_counter()-started)/max(1,len(records)):.1f} с на протокол)")

    if unseen_hits:
        print(f"\n  ПОПАДАНИЯ В КЛАССЫ, КОТОРЫХ НЕТ В ЭТОЙ ВЫБОРКЕ TRAIN: {sum(unseen_hits.values())}")
        for label, n in unseen_hits.most_common(8):
            print(f"    ×{n}  {label[:88]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
