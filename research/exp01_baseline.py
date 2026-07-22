"""Experiment 01 — the trivial baseline: a section is absent iff its cell is empty.

Run first and run it honestly. If `text.strip() == ""` already scores 1.0, there is no
semantic problem here and the rest of the R&D is theatre. If it does not, the rows where
it fails ARE the problem statement — and they are worth reading one by one before writing
a single rule.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from corpus import CRITERIA, PRESENCE_DEFECT, Protocol, load_protocols, train


@dataclass
class Score:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def support(self) -> int:
        return self.tp + self.fn


def evaluate(
    protocols: list[Protocol], predict, criteria=CRITERIA
) -> dict[str, Score]:
    """Score a `predict(criterion, text, protocol) -> bool` per criterion."""
    scores = {c: Score() for c in criteria}
    for protocol in protocols:
        for criterion in criteria:
            predicted = predict(criterion, protocol.text(criterion), protocol)
            actual = protocol.is_absent(criterion)
            score = scores[criterion]
            if predicted and actual:
                score.tp += 1
            elif predicted and not actual:
                score.fp += 1
            elif not predicted and actual:
                score.fn += 1
            else:
                score.tn += 1
    return scores


def report(title: str, scores: dict[str, Score]) -> None:
    print(f"\n{title}")
    print(f"{'критерий':32} {'P':>6} {'R':>6} {'F1':>6} {'TP':>4} {'FP':>4} {'FN':>4} {'n+':>4}")
    print("-" * 76)
    total = Score()
    for criterion, s in scores.items():
        print(
            f"{criterion:32} {s.precision:6.3f} {s.recall:6.3f} {s.f1:6.3f} "
            f"{s.tp:4} {s.fp:4} {s.fn:4} {s.support:4}"
        )
        total.tp += s.tp
        total.fp += s.fp
        total.fn += s.fn
        total.tn += s.tn
    print("-" * 76)
    print(
        f"{'МИКРО (все критерии)':32} {total.precision:6.3f} {total.recall:6.3f} "
        f"{total.f1:6.3f} {total.tp:4} {total.fp:4} {total.fn:4} {total.support:4}"
    )


def is_blank(criterion: str, text: str, protocol: Protocol) -> bool:
    return not text.strip()


def main() -> int:
    rows = train(load_protocols())
    print(f"train: {len(rows)} протоколов, {len(rows) * len(CRITERIA)} решений")

    scores = evaluate(rows, is_blank)
    report("БАЗЛАЙН — «раздел отсутствует ⟺ ячейка пуста»", scores)

    print("\n\nОШИБКИ, КОТОРЫЕ И ЕСТЬ ЗАДАЧА")
    print("=" * 76)
    for criterion in CRITERIA:
        fps = [
            p for p in rows if not p.text(criterion).strip() and not p.is_absent(criterion)
        ]
        fns = [p for p in rows if p.text(criterion).strip() and p.is_absent(criterion)]
        if not fps and not fns:
            continue
        print(f"\n### {criterion}   FP={len(fps)}  FN={len(fns)}")
        if fps:
            print(f"  FP — пусто, но эталон дефекта НЕ ставит ({len(fps)}):")
            for p in fps[:4]:
                other = [d for d in p.defects if d.startswith(criterion)]
                print(f"     №{p.number}: прочие дефекты критерия: {other or '—'}")
        if fns:
            print(f"  FN — текст ЕСТЬ, но эталон говорит «отсутствует» ({len(fns)}):")
            for p in fns[:6]:
                print(f"     №{p.number}: {p.text(criterion)[:110]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
