"""Сравнение пар движков (light[+heavy]) на любом наборе — §11-метрики и дельты по дефектам.

Гоняет продуктовый путь целиком (движок → scoring → словарь) для БАЗОВОЙ и КАНДИДАТНОЙ
пары на одних и тех же протоколах и печатает P/R/F1, статусы, MAE, уровни, разбивку по
критериям и дельту tp/fp/fn по каждому дефекту.

    # только лёгкий (быстро, без LLM):
    uv run python scripts/eval_compare.py --file data/dataset/dataset_augmented_v2.xlsx \
        --split train --light light-core

    # пара old→new с тяжёлым (медленно, локальная LLM):
    uv run python scripts/eval_compare.py --file data/dataset/dataset_augmented_v2.xlsx \
        --split train --limit 120 \
        --light light-plus --heavy llm-heavy-plus \
        --candidate-light light-core --candidate-heavy llm-heavy-rulebook

Датасет не входит в поставку; при отсутствии файла скрипт объясняет это и выходит.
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

from protocol_quality.contracts import Defect, Dictionary, ProtocolDoc  # noqa: E402
from protocol_quality.dictionary import load_dictionary  # noqa: E402
from protocol_quality import registry  # noqa: E402
from protocol_quality.scoring import resolve_band, score_criteria  # noqa: E402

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


def rows(file: Path, split: str) -> Iterator[dict[str, str]]:
    from openpyxl import load_workbook

    sheet = load_workbook(file, data_only=True, read_only=True)["Датасет"]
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
    values: dict[str, Any] = {f: record.get(c, "") for c, f in SECTION_FIELDS.items()}
    values.update({f: record.get(c, "") for c, f in META_FIELDS.items()})
    stamp = "2026-07-24T00:00:00Z"
    return ProtocolDoc(id=record.get("№", "?"), title=record.get("№", "?"),
                       created_at=stamp, updated_at=stamp, values=values)


class Metrics:
    """Аккумулятор §11 по одной паре движков."""

    def __init__(self, dictionary: Dictionary) -> None:
        self.dic = dictionary
        self.by_code = {d.code: d for d in dictionary.defects}
        self.tp = self.fp = self.fn = 0
        self.status_ok = self.status_total = 0
        self.score_errors: list[int] = []
        self.level_ok = 0
        self.n = 0
        self.per_criterion: dict[str, list[int]] = {}
        self.per_defect: dict[str, Counter[str]] = {}  # label -> {tp,fp,fn}

    def add(self, found: list[Defect], record: dict[str, str]) -> None:
        self.n += 1
        unique = {d.code: d for d in found}
        predicted = {self.by_code[c].label for c in unique if c in self.by_code}
        expected = parse_defects(record.get("Дефекты (эталон)", ""))
        self.tp += len(predicted & expected)
        self.fp += len(predicted - expected)
        self.fn += len(expected - predicted)
        for lab in predicted & expected:
            self.per_defect.setdefault(lab, Counter())["tp"] += 1
        for lab in predicted - expected:
            self.per_defect.setdefault(lab, Counter())["fp"] += 1
        for lab in expected - predicted:
            self.per_defect.setdefault(lab, Counter())["fn"] += 1

        results = score_criteria(list(unique.values()), self.dic)
        total = sum(r.earned for r in results)
        band = resolve_band(total, self.dic)
        truth_statuses = parse_statuses(record.get("Статусы (эталон)", ""))
        for result in results:
            truth = truth_statuses.get(result.label)
            if truth is None:
                continue
            self.status_total += 1
            bucket = self.per_criterion.setdefault(result.label, [0, 0])
            bucket[1] += 1
            if truth == result.status:
                self.status_ok += 1
                bucket[0] += 1
        truth_score = record.get("Балл СКК", "")
        if re.fullmatch(r"\d+(\.\d+)?", truth_score):
            self.score_errors.append(abs(total - int(float(truth_score))))
            level = next((b.label for b in self.dic.bands if b.id == band), "")
            self.level_ok += int(level == record.get("Оценка СКК", ""))

    def prf(self) -> tuple[float, float, float]:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f

    def line(self) -> str:
        p, r, f = self.prf()
        mae = sum(self.score_errors) / len(self.score_errors) if self.score_errors else 0.0
        sa = self.status_ok / self.status_total if self.status_total else 0.0
        la = self.level_ok / len(self.score_errors) if self.score_errors else 0.0
        return (f"F1={f:.3f} P={p:.3f} R={r:.3f}  TP/FP/FN={self.tp}/{self.fp}/{self.fn}  "
                f"статусы={sa:.3f} MAE={mae:.1f} уровни={la:.3f}")


def build_engine(name: str, tier: str):
    return registry.resolve_engine(tier, name) if name else None


def evaluate(records, light, heavy, client, dictionary, tag: str = "") -> Metrics:
    m = Metrics(dictionary)
    total = len(records)
    import time as _time

    started = _time.perf_counter()
    for i, record in enumerate(records, 1):
        doc = to_doc(record)
        found = list(light.analyze(doc, dictionary)) if light else []
        if heavy is not None:
            found += heavy.analyze_with_client(doc, dictionary, client)
        m.add(found, record)
        if heavy is not None and (i % 5 == 0 or i == total):
            print(f"  [{tag}] {i}/{total}  {_time.perf_counter() - started:.0f}с",
                  file=sys.stderr, flush=True)
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", default=str(REPO_ROOT / "data" / "dataset" / "dataset.xlsx"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--every", type=int, default=0, help="взять каждую N-ю строку (равномерная выборка по всему сплиту)")
    ap.add_argument("--light", default="light-plus")
    ap.add_argument("--heavy", default="")
    ap.add_argument("--candidate-light", default="")
    ap.add_argument("--candidate-heavy", default="")
    ap.add_argument("--top-defects", type=int, default=15)
    args = ap.parse_args()

    file = Path(args.file)
    if not file.exists():
        print(f"Датасет не найден: {file}\nОн не входит в поставку кода.", file=sys.stderr)
        return 2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dictionary = load_dictionary(REPO_ROOT / "data" / "dictionary.json")

    records = list(rows(file, args.split))
    if args.every > 1:
        records = records[:: args.every]
    if args.limit:
        records = records[: args.limit]

    base_light = build_engine(args.light, "light")
    base_heavy = build_engine(args.heavy, "heavy") if args.heavy else None
    cand_light = build_engine(args.candidate_light, "light") if args.candidate_light else None
    cand_heavy = build_engine(args.candidate_heavy, "heavy") if args.candidate_heavy else None
    compare = cand_light is not None or cand_heavy is not None

    need_llm = base_heavy is not None or cand_heavy is not None
    print("=" * 90)
    print(f"{file.name} split={args.split} n={len(records)}"
          + (f" (LLM: {'да' if need_llm else 'нет'})"))
    print(f"  base : light={args.light} heavy={args.heavy or '—'}")
    if compare:
        print(f"  cand : light={args.candidate_light or args.light} heavy={args.candidate_heavy or '—'}")
    print("=" * 90)

    session = None
    client = None
    if need_llm:
        from protocol_quality.heavy import llm_client
        session = llm_client.session()
        client = session.__enter__()
    try:
        base = evaluate(records, base_light, base_heavy, client, dictionary, tag="base")
        cand = evaluate(records, cand_light or base_light, cand_heavy, client, dictionary, tag="cand") if compare else None
    finally:
        if session is not None:
            session.__exit__(None, None, None)

    print(f"\nBASE : {base.line()}")
    if cand is not None:
        print(f"CAND : {cand.line()}")

    print("\nПО КРИТЕРИЯМ (доля верных статусов) BASE" + (" | CAND" if cand else ""))
    for criterion in dictionary.criteria:
        b = base.per_criterion.get(criterion.label, [0, 0])
        bs = b[0] / b[1] if b[1] else 0.0
        extra = ""
        if cand is not None:
            c = cand.per_criterion.get(criterion.label, [0, 0])
            cs = c[0] / c[1] if c[1] else 0.0
            extra = f"  |  {cs:.3f}"
        print(f"  {criterion.label:32} вес {criterion.weight:>2}   {bs:.3f}{extra}")

    if cand is not None:
        print("\nДЕЛЬТА ПО ДЕФЕКТАМ (recall-эффект: fn base→cand, отсортировано по улучшению)")
        labels = set(base.per_defect) | set(cand.per_defect)
        deltas = []
        for lab in labels:
            b_fn = base.per_defect.get(lab, Counter())["fn"]
            c_fn = cand.per_defect.get(lab, Counter())["fn"]
            b_fp = base.per_defect.get(lab, Counter())["fp"]
            c_fp = cand.per_defect.get(lab, Counter())["fp"]
            deltas.append((c_fn - b_fn, c_fp - b_fp, lab, b_fn, c_fn, b_fp, c_fp))
        for d_fn, d_fp, lab, b_fn, c_fn, b_fp, c_fp in sorted(deltas)[: args.top_defects]:
            print(f"  FN {b_fn:>3}→{c_fn:<3} FP {b_fp:>3}→{c_fp:<3}  {lab[:70]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
