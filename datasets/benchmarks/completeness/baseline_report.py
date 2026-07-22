"""Прогон нынешнего light-детектора полноты по независимому бенчмарку.

Запуск:
    uv run python datasets/benchmarks/completeness/baseline_report.py
    uv run python datasets/benchmarks/completeness/baseline_report.py --errors

Меряется бинарный вопрос «есть дефект в этом разделе», положительный класс — defect=true.

СООТВЕТСТВИЕ ПОДТИПОВ ФОРМУЛИРОВКАМ ДЕТЕКТОРА
Детектор выдаёт пять формулировок, бенчмарк размечен по четырём подтипам. Соответствие
однозначно всюду, кроме анамнеза: там одна точка входа `detect_anamnesis` решает ещё и
какую из двух формулировок выдать, причём они у неё взаимоисключающие. Поэтому анамнез
считается двумя способами, и оба печатаются:

  strict  — засчитывается только «своя» формулировка (собран частично / не отражена
            терапия). Это то, что реально попадёт в отчёт врачу.
  lenient — засчитывается любая находка детектора в этом разделе. Так выглядит вопрос
            «заметил ли детектор хоть что-то», без штрафа за выбор формулировки.

Для Жалоб и Осмотра оба способа совпадают: там формулировка одна на подтип
(EXAM_STRATEGY = "frequent" выдаёт только «дефект описания органов»).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT))

from protocol_quality.light.completeness import (  # noqa: E402
    DEFECT_COMPLAINTS,
    DEFECT_LOCAL,
    DEFECT_ORGANS,
    DEFECT_PARTIAL,
    DEFECT_THERAPY,
    detect_anamnesis,
    detect_complaints,
    detect_exam,
)

FILES = {
    "complaints_detail": "complaints_detail.jsonl",
    "anamnesis_completeness": "anamnesis_completeness.jsonl",
    "anamnesis_therapy": "anamnesis_therapy.jsonl",
    "exam_systems": "exam_systems.jsonl",
}

#: подтип -> (точка входа, формулировка «своя» для strict)
ENTRY = {
    "complaints_detail": (detect_complaints, {DEFECT_COMPLAINTS}),
    "anamnesis_completeness": (detect_anamnesis, {DEFECT_PARTIAL}),
    "anamnesis_therapy": (detect_anamnesis, {DEFECT_THERAPY}),
    "exam_systems": (detect_exam, {DEFECT_ORGANS, DEFECT_LOCAL}),
}

#: заявленные заказчиком числа на его корпусе — для колонки «разрыв»
CORPUS_F1 = {
    "complaints_detail": 0.869,
    "anamnesis_completeness": 1.000,
    "anamnesis_therapy": 1.000,
    "exam_systems": 0.721,
}


def prf(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    total = tp + fp + fn + tn
    return {
        "P": p, "R": r, "F1": f1,
        "acc": (tp + tn) / total if total else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": total,
    }


def load() -> list[dict]:
    rows: list[dict] = []
    for subtype, filename in FILES.items():
        for line in (BENCH_DIR / filename).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def predict(row: dict) -> tuple[bool, bool, list[str]]:
    """(strict-предсказание, lenient-предсказание, выданные формулировки)."""
    entry, own = ENTRY[row["subtype"]]
    findings = entry(row["text"])
    emitted = [f.formulation for f in findings]
    return bool(set(emitted) & own), bool(emitted), emitted


def counts(rows: list[dict], mode: str) -> dict[str, float]:
    tp = fp = fn = tn = 0
    for row in rows:
        strict, lenient, _ = predict(row)
        pred = strict if mode == "strict" else lenient
        gold = row["defect"]
        if gold and pred:
            tp += 1
        elif not gold and pred:
            fp += 1
        elif gold and not pred:
            fn += 1
        else:
            tn += 1
    return prf(tp, fp, fn, tn)


def table(title: str, groups: list[tuple[str, list[dict]]], mode: str) -> None:
    print(f"\n{title}")
    print(f"{'':<26} {'n':>4} {'P':>6} {'R':>6} {'F1':>6} {'acc':>6} "
          f"{'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4}")
    for name, rows in groups:
        if not rows:
            continue
        m = counts(rows, mode)
        print(f"{name:<26} {m['n']:>4} {m['P']:>6.3f} {m['R']:>6.3f} {m['F1']:>6.3f} "
              f"{m['acc']:>6.3f} {m['tp']:>4} {m['fp']:>4} {m['fn']:>4} {m['tn']:>4}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", action="store_true", help="выписать все ошибки")
    args = ap.parse_args()

    rows = load()
    by_subtype = defaultdict(list)
    for row in rows:
        by_subtype[row["subtype"]].append(row)

    print("=" * 84)
    print("НЫНЕШНИЙ ДЕТЕКТОР (protocol_quality/light/completeness.py) НА БЕНЧМАРКЕ")
    print("=" * 84)

    for mode in ("strict", "lenient"):
        table(
            f"[{mode}] по подтипам",
            [(s, by_subtype[s]) for s in FILES] + [("МИКРО (все 440)", rows)],
            mode,
        )

    print("\n" + "=" * 84)
    print("РАЗРЫВ С КОРПУСОМ ЗАКАЗЧИКА (F1, положительный класс = дефект)")
    print("=" * 84)
    print(f"{'подтип':<26} {'корпус':>8} {'бенчмарк':>9} {'разрыв':>8}")
    for subtype in FILES:
        bench = counts(by_subtype[subtype], "strict")["F1"]
        corpus = CORPUS_F1[subtype]
        print(f"{subtype:<26} {corpus:>8.3f} {bench:>9.3f} {bench - corpus:>+8.3f}")

    print("\n" + "=" * 84)
    print("[strict] ПО DIFFICULTY")
    print("=" * 84)
    for subtype in FILES:
        groups = [
            (f"  {d}", [r for r in by_subtype[subtype] if r["difficulty"] == d])
            for d in ("easy", "medium", "hard")
        ]
        table(subtype, groups, "strict")
    table(
        "ВСЕ ПОДТИПЫ вместе",
        [(f"  {d}", [r for r in rows if r["difficulty"] == d])
         for d in ("easy", "medium", "hard")],
        "strict",
    )

    # доля СПОРНЫХ среди ошибок — сколько провала объясняется спорной разметкой
    print("\n" + "=" * 84)
    print("СКОЛЬКО ОШИБОК ПРИХОДИТСЯ НА СПОРНУЮ РАЗМЕТКУ")
    print("=" * 84)
    errs = [r for r in rows if predict(r)[0] != r["defect"]]
    disputed = [r for r in errs if "СПОРНО" in r.get("note", "")]
    all_disputed = [r for r in rows if "СПОРНО" in r.get("note", "")]
    print(f"ошибок всего: {len(errs)} из {len(rows)}")
    print(f"из них помечено СПОРНО: {len(disputed)} ({len(disputed)/len(errs):.1%})")
    print(f"для сравнения, доля СПОРНО во всём наборе: "
          f"{len(all_disputed)/len(rows):.1%}")
    clean_errs = [r for r in errs if r not in disputed]
    print(f"бесспорных ошибок: {len(clean_errs)} — это нижняя граница провала")

    if args.errors:
        print("\n" + "=" * 84)
        print("ВСЕ ОШИБКИ [strict]")
        print("=" * 84)
        for row in errs:
            strict, _, emitted = predict(row)
            kind = "FP (ложное обвинение)" if not row["defect"] else "FN (пропуск)"
            print(f"\n--- {row['id']} [{row['difficulty']}] {kind}")
            print(f"    эталон={row['defect']} предсказано={strict} выдано={emitted}")
            print(f"    TEXT: {row['text'][:260]}")
            print(f"    NOTE: {row['note'][:200]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
