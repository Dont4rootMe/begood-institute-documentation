"""The single owner of score arithmetic.

An engine produces DEFECTS ONLY. This module turns those defects into one
`CriterionResult` per criterion plus a total `Score`, and nothing else in the system —
least of all the frontend — is allowed to recompute any part of it. One owner per fact.

THE SCORING RULE
================

    балл = 100 − Σ по критериям, где ЕСТЬ дефект:
             красный → полный вес критерия
             жёлтый  → ceil(вес / 2)

AT MOST ONE DEDUCTION PER CRITERION. A criterion is charged for its WORST defect and
nothing more: five missing dosages and one missing dosage cost Лекарственные средства
the same 18 points. Defects do NOT accumulate.

THIS IS NOT A HYPOTHESIS — IT IS CONFIRMED, 420/420
---------------------------------------------------
The ТЗ states the criteria and the weights but never writes the arithmetic down, so the
rule was recovered numerically from the labelled data: for each of the 420 train
protocols, take the customer's own «Статусы (эталон)», apply the rule above, and compare
against the customer's own «Балл СКК». All 420 match exactly. Three roundings were
tried on the жёлтый half-weight:

    floor(вес/2)              115 / 420   ← wrong
    ceil(вес/2)               420 / 420   ← the rule
    round-half-to-even        420 / 420   ← indistinguishable HERE, see below

`round` is not evidence for anything: every one of the seven weights halves to either an
integer or an exact .5 whose nearest even neighbour happens to lie upward (35→17.5→18,
11→5.5→6, 7→3.5→4), so on THIS weight vector it cannot disagree with `ceil`. Change a
weight to 9 and the two part ways. `ceil` is the rule because it is the one that is
determined by the data rather than by a coincidence of it; `research/` re-derives this
and `tests/test_scoring.py` re-checks all 420 rows.

The earlier implementation — fractional shares (½ for defect, ¼ for risk) accumulating
across findings — is gone. It reproduced 0 of the 420 protocols.

REMAINING STEPS
---------------
  * A criterion's `status` is the WORST severity among its defects, «зелёный» when it
    has none. `earned` is `weight` minus that criterion's single deduction.
  * `total` is the sum of `earned`, i.e. 100 minus the deductions, clamped to 0..100.
  * `band` is the band from the dictionary whose inclusive `[min, max]` contains the
    total. Band policy is data, never a constant here.

ALL SEVEN criteria are always returned, in dictionary `order`, including untouched ones
at full weight — §6 of the ТЗ requires it, and a report that omitted green criteria would
leave the specialist unable to tell "checked, fine" from "not checked".
"""

from __future__ import annotations

import math
import warnings
from typing import Iterable, Mapping, Sequence

from protocol_quality.contracts import (
    BandId,
    CriterionResult,
    Defect,
    Dictionary,
    Score,
    StatusId,
)

#: Severity ranking, worst first. Used to pick a criterion's status AND its deduction:
#: both are decided by the worst defect present, not the first or the last one seen.
_SEVERITY_RANK: Mapping[str, int] = {"красный": 2, "жёлтый": 1, "зелёный": 0}

#: Status of a criterion with no defects.
_CLEAN: StatusId = "зелёный"


def deduction_for(severity: str, weight: int) -> int:
    """Points a criterion worth `weight` loses when its worst defect is `severity`.

    The one place the severity → points rule is expressed:
        красный → the whole weight;
        жёлтый  → ceil(weight / 2)  — rounded UP, confirmed on 420/420 train protocols
                  (floor reproduces only 115 of them);
        зелёный / anything unrecognised → nothing.

    An unknown severity costs zero rather than guessing. A finding the vocabulary does
    not describe must not silently move a number the user will argue about.
    """
    if severity == "красный":
        return weight
    if severity == "жёлтый":
        return math.ceil(weight / 2)
    return 0


def score_criteria(
    defects: Iterable[Defect], dictionary: Dictionary
) -> tuple[CriterionResult, ...]:
    """Grade every criterion in the dictionary against the findings.

    Returns all seven results in dictionary order. `label` and `weight` are copied from
    the dictionary so the UI needs no second lookup to render a row, and `defect_ids`
    preserves the order the defects arrived in, so the flat `defects` list and the nested
    rows tell the same story in the same sequence.

    Every defect on a criterion is REPORTED; only the worst one is CHARGED. The
    specialist sees all four problems with the prescription and is docked for one — which
    is what the customer's own labelling does.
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

        status: StatusId = _CLEAN
        for defect in found:
            if _SEVERITY_RANK.get(defect.severity, 0) > _SEVERITY_RANK[status]:
                status = defect.severity

        # ONE deduction, for the worst severity present. Not a sum over `found`.
        earned = criterion.weight - deduction_for(status, criterion.weight)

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

    The ТЗ's ranges (88-100 / 60-87 / <=58) leave 59 covered by nothing, and 59 is
    reachable — Лекарственные средства красный (-35) plus Осмотр жёлтый (-6) hits it
    exactly. The question is open with the customer, so `dictionary.json` keeps the ТЗ's
    ranges verbatim rather than inventing coverage that would hide the gap.

    Something still has to be returned for such a total: refusing to grade a protocol the
    engine successfully analysed is a worse answer than grading it conservatively. So an
    uncovered total falls back to the NEAREST band, ties going to the LOWER one — a QC
    tool that guesses should guess against the document, never in its favour. 59 is one
    point from both 58 and 60 and therefore lands in «плохой». The fallback warns, so the
    case shows up in logs instead of passing silently.

    When the customer answers, edit one number in `dictionary.json`; this branch becomes
    dead code and no scoring logic changes.
    """
    for band in dictionary.bands:
        if band.min <= total <= band.max:
            return band.id

    def distance(band: object) -> tuple[int, int]:
        lo, hi = band.min, band.max  # type: ignore[attr-defined]
        return (lo - total if total < lo else total - hi, lo)

    nearest = min(dictionary.bands, key=distance)
    warnings.warn(
        f"Балл {total} не покрыт ни одним диапазоном словаря "
        f"{[(b.id, b.min, b.max) for b in dictionary.bands]}; "
        f"использован ближайший диапазон «{nearest.id}». Это известный пробел ТЗ "
        f"(88-100 / 60-87 / <=58 оставляют 59 без диапазона), вопрос заказчику открыт.",
        RuntimeWarning,
        stacklevel=2,
    )
    return nearest.id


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
