"""Experiment 02 — is the perfect baseline real, or is the corpus degenerate?

exp01 scored 1.000 with `text.strip() == ""`. Two very different worlds produce that:

  (a) the task is genuinely easy, or
  (b) the SYNTHETIC generator produced "absent" by blanking the cell, so the corpus
      contains no semantically-empty-but-non-blank section at all — and the metric
      cannot see the very failure mode a real clinic would produce every day.

Distinguishing them decides where the remaining week goes, so it gets its own experiment.
The probes: how short does a *present* section get, do any vacuous phrasings occur
anywhere in the file (including the unlabelled test split, which is what we are actually
scored on), and how do the nine REAL protocols behave.
"""

from __future__ import annotations

import re
import sys
from collections import Counter

from corpus import CRITERIA, load_protocols

#: Phrasings a doctor writes when there is nothing to report. A section containing only
#: one of these is filled in the string sense and absent in the clinical sense — the gap
#: exp01 could not measure.
VACUOUS_PATTERNS = [
    r"^не\s+пров",           # не проводился / не проводилось
    r"^не\s+назнач",
    r"^не\s+собран",
    r"^не\s+предъявл",
    r"^не\s+установл",
    r"^нет\b",
    r"^отсутств",
    r"^без\s+особенн",
    r"^б/?о\.?$",
    r"^данн\w*\s+нет",
    r"^нет\s+данн",
    r"^не\s+требу",
    r"^отказ",
    r"^-+$",
    r"^—+$",
    r"^\.+$",
    r"^n/?a$",
]
VACUOUS_RE = re.compile("|".join(VACUOUS_PATTERNS), re.IGNORECASE)


def main() -> int:
    protocols = load_protocols()
    by_split = Counter(p.split for p in protocols)
    print(f"корпус: {dict(by_split)}\n")

    print("ДЛИНА ЗАПОЛНЕННЫХ РАЗДЕЛОВ (символов), по всем 609 строкам")
    print(f"{'критерий':32} {'пусто':>6} {'мин':>5} {'p05':>5} {'медиана':>8} {'макс':>6}")
    print("-" * 70)
    for criterion in CRITERIA:
        lengths = sorted(
            len(p.text(criterion).strip())
            for p in protocols
            if p.text(criterion).strip()
        )
        blank = sum(1 for p in protocols if not p.text(criterion).strip())
        p05 = lengths[len(lengths) // 20] if lengths else 0
        median = lengths[len(lengths) // 2] if lengths else 0
        print(
            f"{criterion:32} {blank:6} {lengths[0]:5} {p05:5} {median:8} {lengths[-1]:6}"
        )

    print("\n\nСАМЫЕ КОРОТКИЕ ЗАПОЛНЕННЫЕ РАЗДЕЛЫ — тут и живут ловушки")
    print("=" * 78)
    for criterion in CRITERIA:
        filled = [
            (len(p.text(criterion).strip()), p)
            for p in protocols
            if p.text(criterion).strip()
        ]
        filled.sort(key=lambda pair: pair[0])
        print(f"\n### {criterion}")
        for length, p in filled[:5]:
            mark = ""
            if p.labelled:
                mark = "ОТСУТСТВУЕТ" if p.is_absent(criterion) else "присутствует"
            print(f"  [{length:>4} симв, {p.split:9} {mark:12}] {p.text(criterion).strip()[:95]!r}")

    print("\n\nПОИСК СЕМАНТИЧЕСКИ ПУСТЫХ ФОРМУЛИРОВОК ВО ВСЁМ ФАЙЛЕ")
    print("=" * 78)
    hits = 0
    for criterion in CRITERIA:
        found = [
            p
            for p in protocols
            if (text := p.text(criterion).strip()) and VACUOUS_RE.match(text)
        ]
        if found:
            hits += len(found)
            print(f"\n### {criterion} — {len(found)} шт.")
            for p in found[:8]:
                mark = ""
                if p.labelled:
                    mark = "ОТСУТСТВУЕТ" if p.is_absent(criterion) else "присутствует"
                print(f"  [{p.split:9} {mark:12}] {p.text(criterion).strip()[:90]!r}")
    if not hits:
        print(
            "\n  НИ ОДНОГО. Во всех 609 строках нет ни одного раздела, который был бы\n"
            "  заполнен строкой, но пуст по смыслу. Корпус вырожден по этой оси:\n"
            "  «отсутствует» в нём всегда буквально пустая ячейка."
        )

    print("\n\nДЕВЯТЬ РЕАЛЬНЫХ ПРОТОКОЛОВ (reference) — что в них с разделами")
    print("=" * 78)
    for p in [p for p in protocols if p.split == "reference"]:
        state = []
        for criterion in CRITERIA:
            text = p.text(criterion).strip()
            short = criterion.split()[0][:6]
            state.append(f"{short}={'ПУСТО' if not text else len(text)}")
        print(f"  №{p.number:>4}: " + "  ".join(state))
    return 0


if __name__ == "__main__":
    sys.exit(main())
