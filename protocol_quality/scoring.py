"""The single owner of score arithmetic.

An engine produces DEFECTS ONLY. This module turns those defects into one
`CriterionResult` per criterion plus a total `Score`, and nothing else in the system —
least of all the frontend — is allowed to recompute any part of it. One owner per fact.

THE SCORING RULE (provisional until the ТЗ lands; deliberately kept to a few lines so
swapping it is a small, reviewable diff):

  1. Every criterion starts at its full `weight`. The seven weights sum to exactly 100,
     so the total is literally "points out of 100".
  2. Findings subtract from their criterion, as a share of its weight (see
     `SEVERITY_COST_SHARE`):
       * a `defect`-severity finding costs HALF the weight, ROUNDED UP
         (a criterion worth 35 keeps 17; two defects zero it);
       * a `risk`-severity finding costs a QUARTER, ROUNDED UP.
     Costs accumulate, and `earned` is floored at 0 — ten missing dosages are one broken
     criterion, not a negative score.
  3. A criterion's status is the WORST severity among its findings, and `norm` when it
     has none.
  4. `total` is the sum of `earned`, clamped to 0..100.
  5. `band` is the band from the dictionary whose inclusive `[min, max]` contains the
     total. Band policy is data, never a constant here: the case deck's 88-100 / 60-87 /
     <=58 leaves 59 undefined and we resolve it in `dictionary.json`, so changing that
     decision is a one-line edit to a JSON file rather than a code change.

ALL SEVEN criteria are always returned, in dictionary `order`, including untouched ones
at full weight. An empty green row is information — "this was checked and it is fine" —
and a report that omitted norm criteria would leave the specialist unable to tell
"checked, fine" from "not checked".
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from protocol_quality.contracts import (
    BandId,
    CriterionResult,
    Defect,
    Dictionary,
    Score,
    StatusId,
)

#: Severity ranking, worst first. Used to pick a criterion's status: the status is the
#: worst finding present, not the first or the last one seen.
_SEVERITY_RANK: Mapping[str, int] = {"defect": 2, "risk": 1, "norm": 0}


# Share of a criterion's weight that one finding of each severity costs. Deductions
# accumulate, so two defects on the same criterion zero it while one leaves half the
# points standing.
#
# PROVISIONAL — the ТЗ has not landed and does not yet price individual defect codes.
# The earlier rule was "one defect zeroes the criterion outright", which saturates: on
# real protocols a document with five findings and a gutted one with nine both scored
# 36, so the number stopped discriminating and every protocol landed in «Плохой». The
# case needs the score spread across 0..100 with three populated bands (the dataset is
# 600 examples split evenly across Хороший / Средний / Плохой), so a single finding must
# cost real points without exhausting the criterion.
#
# When the ТЗ prices defects individually, give each dictionary entry its own cost and
# read it here — that is the only change this module should need.
SEVERITY_COST_SHARE: dict[str, float] = {
    "defect": 0.5,
    "risk": 0.25,
}


def deduction_for(severity: str, weight: int) -> int:
    """Points a single finding of `severity` costs a criterion worth `weight`.

    The one place the severity → points rule is expressed. An unknown severity costs
    nothing rather than guessing — a finding the vocabulary does not describe must not
    silently move a number the user will argue about.

    Rounds up, so a finding always costs at least one point even on the lightest
    criterion (Жалобы, weight 4): a defect the reviewer can see but that moves no number
    reads as a bug.
    """
    share = SEVERITY_COST_SHARE.get(severity)
    if share is None:
        return 0
    return min(weight, math.ceil(weight * share))


def score_criteria(
    defects: Iterable[Defect], dictionary: Dictionary
) -> tuple[CriterionResult, ...]:
    """Grade every criterion in the dictionary against the findings.

    Returns all seven results in dictionary order. `label` and `weight` are copied from
    the dictionary so the UI needs no second lookup to render a row, and `defect_ids`
    preserves the order the defects arrived in, so the flat `defects` list and the nested
    rows tell the same story in the same sequence.
    """
    grouped: dict[str, list[Defect]] = {c.id: [] for c in dictionary.criteria}
    for defect in defects:
        bucket = grouped.get(defect.criterion_id)
        # A finding whose criterion is not in the dictionary cannot be scored against
        # anything. Engines cannot produce one — `registry.run_tier` conforms every
        # defect to its dictionary definition before scoring ever sees it — so this is a
        # guard, not a path.
        if bucket is not None:
            bucket.append(defect)

    results: list[CriterionResult] = []
    for criterion in dictionary.criteria:
        found = grouped[criterion.id]

        earned = criterion.weight
        status: StatusId = "norm"
        for defect in found:
            earned -= deduction_for(defect.severity, criterion.weight)
            if _SEVERITY_RANK.get(defect.severity, 0) > _SEVERITY_RANK[status]:
                status = defect.severity

        results.append(
            CriterionResult(
                id=criterion.id,
                label=criterion.label,
                weight=criterion.weight,
                status=status,
                earned=max(0, min(criterion.weight, earned)),
                defect_ids=tuple(d.id for d in found),
            )
        )

    return tuple(results)


def resolve_band(total: int, dictionary: Dictionary) -> BandId:
    """Find the band whose inclusive range contains `total`.

    The dictionary loader proves at startup that the bands cover 0..100 with no gap and
    no overlap, so exactly one band always matches. A `ValueError` here therefore means
    scoring was handed a dictionary that never went through `load_dictionary` — worth
    failing on rather than papering over with a default band.
    """
    for band in dictionary.bands:
        if band.min <= total <= band.max:
            return band.id
    raise ValueError(
        f"Оценка {total} не попадает ни в один диапазон словаря: "
        f"{[(b.id, b.min, b.max) for b in dictionary.bands]}"
    )


def compute_score(defects: Iterable[Defect], dictionary: Dictionary) -> Score:
    """Total the earned points and resolve the band."""
    criteria = score_criteria(defects, dictionary)
    total = max(0, min(100, sum(c.earned for c in criteria)))
    return Score(total=total, band=resolve_band(total, dictionary))


def score(
    defects: Iterable[Defect], dictionary: Dictionary
) -> tuple[list[CriterionResult], Score]:
    """Grade and total in one pass — the entry point the web layer calls.

    `score_criteria` and `compute_score` stay public because they are independently
    meaningful and independently tested, but callers that need both should use this: it
    grades once instead of twice, and it cannot return a total that disagrees with the
    rows it came with.
    """
    materialised: Sequence[Defect] = list(defects)
    criteria = score_criteria(materialised, dictionary)
    total = max(0, min(100, sum(c.earned for c in criteria)))
    return list(criteria), Score(total=total, band=resolve_band(total, dictionary))


__all__ = [
    "compute_score",
    "deduction_for",
    "resolve_band",
    "score",
    "score_criteria",
]
