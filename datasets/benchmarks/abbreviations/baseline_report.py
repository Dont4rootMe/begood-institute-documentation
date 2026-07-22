"""Прогон НЫНЕШНЕГО детектора по независимому бенчмарку.

    uv run python datasets/benchmarks/abbreviations/baseline_report.py

На вырожденном корпусе заказчика `cmp01_abbrev` даёт F1=1.000.
Здесь меряется то же правило на текстах, которых он не видел.
Разрыв между двумя цифрами — и есть цена самообмана.

Меряются два уровня:

* **span** — попал ли детектор в конкретное сокращение (пересечение спанов);
  это то, что нужно для подсветки;
* **раздел** — сказал ли детектор «в разделе есть сокращения» хоть что-то;
  это буквальная формулировка дефекта из справочника.

Для сравнения — наивная регулярка `\\b[А-Яа-яЁё]{2,5}\\.`.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "research"))

from cmp01_abbrev import find_abbreviations  # noqa: E402

FILES = ["medical_gastro.jsonl", "medical_other.jsonl", "nonmedical.jsonl", "adversarial.jsonl"]

_NAIVE = re.compile(r"\b[А-Яа-яЁё]{2,5}\.")


def predict_current(text: str) -> list[tuple[int, int]]:
    return [(a.start, a.end) for a in find_abbreviations(text)]


def predict_naive(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _NAIVE.finditer(text)]


DETECTORS = {"cmp01 (нынешний)": predict_current, "наивная регулярка": predict_naive}


@dataclass
class Score:
    """Накопитель TP/FP/FN. Один и тот же для span- и разделоуровня."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def p(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def r(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        return 2 * self.p * self.r / (self.p + self.r) if self.p + self.r else 0.0

    def row(self) -> str:
        return f"{self.p:>7.3f}{self.r:>8.3f}{self.f1:>8.3f}{self.tp:>7}{self.fp:>6}{self.fn:>6}"


@dataclass
class Bucket:
    """Все срезы одного детектора."""

    span: Score = field(default_factory=Score)
    sect: Score = field(default_factory=Score)
    by_file: dict[str, Score] = field(default_factory=lambda: defaultdict(Score))
    by_kind: dict[str, Score] = field(default_factory=lambda: defaultdict(Score))
    by_diff: dict[str, Score] = field(default_factory=lambda: defaultdict(Score))
    fp_tokens: defaultdict[str, int] = field(default_factory=lambda: defaultdict(int))
    fn_tokens: defaultdict[str, int] = field(default_factory=lambda: defaultdict(int))


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def load_all() -> list[tuple[str, dict]]:
    rows = []
    for fname in FILES:
        for line in (HERE / fname).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append((fname, json.loads(line)))
    return rows


def evaluate(rows: list[tuple[str, dict]], predict) -> Bucket:
    b = Bucket()
    for fname, o in rows:
        text = o["text"]
        gold = [(tuple(a["span"]), a) for a in o["abbreviations"]]
        pred = predict(text)
        diff = o["difficulty"]

        matched_pred: set[int] = set()
        for gspan, ann in gold:
            hit = next((i for i, p in enumerate(pred) if overlaps(p, gspan)), None)
            kind = ann["kind"]
            if hit is None:
                b.span.fn += 1
                b.by_file[fname].fn += 1
                b.by_kind[kind].fn += 1
                b.by_diff[diff].fn += 1
                b.fn_tokens[ann["surface"]] += 1
            else:
                matched_pred.add(hit)
                b.span.tp += 1
                b.by_file[fname].tp += 1
                b.by_kind[kind].tp += 1
                b.by_diff[diff].tp += 1

        for i, p in enumerate(pred):
            if i not in matched_pred:
                b.span.fp += 1
                b.by_file[fname].fp += 1
                b.by_diff[diff].fp += 1
                b.fp_tokens[text[p[0] : p[1]]] += 1

        # уровень раздела: буквальный дефект «в разделе присутствуют сокращения»
        g_any, p_any = bool(gold), bool(pred)
        if g_any and p_any:
            b.sect.tp += 1
        elif p_any:
            b.sect.fp += 1
        elif g_any:
            b.sect.fn += 1
    return b


HEAD = f"{'':<30}{'P':>7}{'R':>8}{'F1':>8}{'TP':>7}{'FP':>6}{'FN':>6}"


def table(title: str, items: list[tuple[str, Score]]) -> None:
    print(f"\n{title}")
    print(HEAD)
    for label, sc in items:
        print(f"{label:<30}{sc.row()}")


def main() -> int:
    rows = load_all()
    print("=" * 78)
    print(f"БАЗОВЫЙ ПРОГОН: {len(rows)} примеров, "
          f"{sum(len(o['abbreviations']) for _, o in rows)} размеченных сокращений")
    print("=" * 78)

    results = {}
    for name, fn in DETECTORS.items():
        results[name] = evaluate(rows, fn)

    table("ИТОГО, уровень span (попадание в конкретное сокращение)",
          [(n, b.span) for n, b in results.items()])
    table("ИТОГО, уровень раздела (есть ли сокращения вообще)",
          [(n, b.sect) for n, b in results.items()])

    for name, b in results.items():
        print("\n" + "─" * 78)
        print(f"ДЕТЕКТОР: {name}")
        print("─" * 78)
        table("по файлам (span)", [(f, b.by_file[f]) for f in FILES])
        table("по kind (span; FP не имеют kind и в срез не входят)",
              sorted(((k, s) for k, s in b.by_kind.items()), key=lambda x: -(x[1].tp + x[1].fn)))
        table("по difficulty (span)",
              [(d, b.by_diff[d]) for d in ("easy", "medium", "hard")])

        top_fp = sorted(b.fp_tokens.items(), key=lambda x: -x[1])[:15]
        top_fn = sorted(b.fn_tokens.items(), key=lambda x: -x[1])[:15]
        print("\n  топ ложных срабатываний: " + ", ".join(f"{t!r}×{c}" for t, c in top_fp))
        print("  топ пропусков:           " + ", ".join(f"{t!r}×{c}" for t, c in top_fn))

    return 0


if __name__ == "__main__":
    sys.exit(main())
