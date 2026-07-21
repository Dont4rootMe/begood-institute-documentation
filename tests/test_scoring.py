"""Score arithmetic and band resolution.

Scoring is the one place in the system that owns a number the user will argue about. An
engine produces defects; scoring turns them into `CriterionResult[]` and a `Score`; the
frontend renders what it is given and recomputes nothing. These tests police that
boundary — none of them asserts "protocol X scores 74", because that would be a test of
whichever engine happens to be plugged in this week.

THE BAND POLICY IS DATA, AND IT IS TESTED AS DATA. The case deck specifies
88-100 / 60-87 / <=58 and therefore leaves 59 undefined; `data/dictionary.json` assigns
it to `medium`. Two separate things have to be true, so there are two separate kinds of
test below:

  * the *policy* — what the shipped dictionary says about each boundary, especially the
    58/59/60 and 87/88 edges. If the client rules on the gap differently, exactly one of
    these tests changes, next to a one-line edit of the JSON.
  * the *implementation* — that the band `scoring.score` puts on a report agrees with
    the band those ranges imply, for every total the scorer can actually produce. This
    is checked by cross-referencing rather than by hardcoding, so it keeps testing the
    policy and not our guess at it.
"""

from __future__ import annotations

import itertools

import pytest

from protocol_quality.contracts import (
    CriterionResult,
    Defect,
    Dictionary,
    Score,
    Severity,
)
from protocol_quality.scoring import compute_score, resolve_band, score, score_criteria
from tests import real_dictionary


@pytest.fixture(scope="module")
def dictionary() -> Dictionary:
    return real_dictionary()


def defect_for(
    criterion_id: str, severity: Severity, dictionary: Dictionary, nth: int = 0
) -> Defect:
    """Build a finding of the requested severity using a real code from the closed
    dictionary, so a test never smuggles in a code no engine could have emitted.

    `nth` picks a different real code of the same severity, so a test can stack two
    distinct findings on one criterion — which is what deduction accumulation needs.
    """
    matching = [
        d
        for d in dictionary.defects
        if d.criterion_id == criterion_id and d.severity == severity
    ]
    definition = matching[nth % len(matching)]
    return Defect(
        id=f"t-{criterion_id}-{severity}-{nth}",
        code=definition.code,
        criterion_id=definition.criterion_id,
        severity=definition.severity,
        tier="light",
        message="тестовая находка",
    )


def criteria_for(defects: list[Defect], dictionary: Dictionary) -> list[CriterionResult]:
    return list(score_criteria(defects, dictionary))


def score_for(defects: list[Defect], dictionary: Dictionary) -> Score:
    return compute_score(defects, dictionary)


def band_by_policy(total: int, dictionary: Dictionary) -> str:
    """The band the dictionary's ranges imply for `total`.

    Deliberately a re-derivation from the data rather than a call into `scoring`: it is
    the reference `resolve_band` is checked against, so it must not share code with the
    thing under test.
    """
    matches = [b.id for b in dictionary.bands if b.min <= total <= b.max]
    assert len(matches) == 1, f"{total} попадает в диапазоны: {matches}"
    return matches[0]


def every_criterion_status_combination(dictionary: Dictionary):
    """All 3^7 assignments of norm/risk/defect across the seven criteria.

    Exhaustive because it is cheap (2187 cases) and because it is the only way to be
    sure the band cross-check below sees the whole reachable range of totals rather than
    a handful of totals someone thought to write down.
    """
    ids = [c.id for c in dictionary.criteria]
    for severities in itertools.product((None, "risk", "defect"), repeat=len(ids)):
        yield [
            defect_for(cid, sev, dictionary)
            for cid, sev in zip(ids, severities)
            if sev is not None
        ]


# --- The weight invariant -----------------------------------------------------


def test_criterion_weights_sum_to_exactly_one_hundred(dictionary: Dictionary) -> None:
    """The whole score is expressible as "points out of 100" only because of this. If it
    ever fails, every earned/weight ratio in the UI becomes a lie."""
    assert sum(c.weight for c in dictionary.criteria) == 100


def test_there_are_exactly_seven_criteria(dictionary: Dictionary) -> None:
    """The criteria set is closed and fixed at 7 by the case."""
    assert len(dictionary.criteria) == 7


# --- All seven criteria, always, in order -------------------------------------


def test_a_clean_protocol_still_reports_all_seven_criteria(dictionary: Dictionary) -> None:
    """An empty green row is information — "this was checked and it is fine". A report
    that omitted norm criteria would leave the specialist unable to tell "checked, fine"
    from "not checked"."""
    results = criteria_for([], dictionary)

    assert len(results) == 7
    assert all(r.status == "norm" for r in results)
    assert all(tuple(r.defect_ids) == () for r in results)


def test_criteria_come_back_in_dictionary_order(dictionary: Dictionary) -> None:
    """The dictionary is already sorted by descending weight, so the client renders the
    list as received and never sorts. Ordering is therefore a contract, not a detail."""
    expected = [c.id for c in dictionary.criteria]

    for defects in (
        [],
        [defect_for("complaints", "defect", dictionary)],
        [
            defect_for("lab", "defect", dictionary),
            defect_for("medications", "risk", dictionary),
        ],
    ):
        assert [r.id for r in criteria_for(defects, dictionary)] == expected


def test_all_seven_are_present_whatever_the_engine_found(dictionary: Dictionary) -> None:
    expected = [c.id for c in dictionary.criteria]

    for defects in every_criterion_status_combination(dictionary):
        assert [r.id for r in criteria_for(defects, dictionary)] == expected


def test_criterion_labels_and_weights_are_copied_from_the_dictionary(
    dictionary: Dictionary,
) -> None:
    """Copied, so the UI needs no second lookup to render a row."""
    by_id = {c.id: c for c in dictionary.criteria}

    for result in criteria_for([], dictionary):
        assert result.label == by_id[result.id].label
        assert result.weight == by_id[result.id].weight


# --- Severity arithmetic ------------------------------------------------------


def test_a_defect_costs_half_its_criterion_and_two_zero_it(dictionary: Dictionary) -> None:
    """One defect must hurt without exhausting the criterion — that headroom is what
    keeps the total spread across the three bands instead of pinning every protocol to
    «Плохой». Two findings on one criterion do exhaust it."""
    criterion = next(c for c in dictionary.criteria if c.id == "medications")

    one = next(
        r
        for r in criteria_for([defect_for("medications", "defect", dictionary)], dictionary)
        if r.id == "medications"
    )
    assert one.status == "defect"
    assert 0 < one.earned < criterion.weight
    assert one.earned * 2 in (criterion.weight, criterion.weight - 1)

    two = next(
        r
        for r in criteria_for(
            [
                defect_for("medications", "defect", dictionary, nth=0),
                defect_for("medications", "defect", dictionary, nth=1),
            ],
            dictionary,
        )
        if r.id == "medications"
    )
    assert two.earned == 0


def test_a_risk_costs_a_quarter_of_its_criterion(dictionary: Dictionary) -> None:
    """Asserted as a range rather than a literal, because the rounding rule for odd
    weights is a product decision that may still move. What must not move is that a risk
    costs strictly less than a defect and never the whole criterion."""
    for criterion in dictionary.criteria:
        if not any(
            d.criterion_id == criterion.id and d.severity == "risk"
            for d in dictionary.defects
        ):
            continue

        risk = next(
            r
            for r in criteria_for([defect_for(criterion.id, "risk", dictionary)], dictionary)
            if r.id == criterion.id
        )

        assert risk.status == "risk"
        assert 0 < risk.earned < criterion.weight
        # Costs a quarter, so roughly three quarters survive — and always strictly more
        # than a defect on the same criterion would leave.
        assert risk.earned * 4 >= criterion.weight * 2


def test_a_defect_outranks_a_risk_on_the_same_criterion(dictionary: Dictionary) -> None:
    """Status is the worst finding present, not the first or the last one."""
    defects = [
        defect_for("main_diagnosis", "risk", dictionary),
        defect_for("main_diagnosis", "defect", dictionary),
    ]
    result = next(r for r in criteria_for(defects, dictionary) if r.id == "main_diagnosis")

    assert result.status == "defect"
    # Both findings are charged, so this must sit strictly below what the defect alone
    # would leave — otherwise deductions silently stop accumulating.
    lone_defect = next(
        r
        for r in criteria_for(
            [defect_for("main_diagnosis", "defect", dictionary)], dictionary
        )
        if r.id == "main_diagnosis"
    )
    assert result.earned < lone_defect.earned


def test_a_defect_does_not_leak_into_other_criteria(dictionary: Dictionary) -> None:
    defects = [defect_for("lab", "defect", dictionary)]
    results = {r.id: r for r in criteria_for(defects, dictionary)}

    assert results["lab"].status == "defect"
    for other in results.values():
        if other.id != "lab":
            assert other.status == "norm"
            assert other.earned == other.weight


def test_every_defect_id_is_listed_against_its_criterion(dictionary: Dictionary) -> None:
    """`defect_ids` is how the flat `defects` list is joined back to the nested criteria
    rows. If an id goes missing here, the UI silently drops a finding."""
    defects = [
        defect_for("medications", "defect", dictionary),
        defect_for("medications", "risk", dictionary),
        defect_for("complaints", "defect", dictionary),
    ]
    results = {r.id: r for r in criteria_for(defects, dictionary)}

    assert set(results["medications"].defect_ids) == {
        d.id for d in defects if d.criterion_id == "medications"
    }
    assert set(results["complaints"].defect_ids) == {
        d.id for d in defects if d.criterion_id == "complaints"
    }
    assert tuple(results["lab"].defect_ids) == ()


def test_the_join_between_criteria_and_defects_is_total_in_both_directions(
    dictionary: Dictionary,
) -> None:
    """No dangling id, no orphaned defect. The UI resolves `defect_ids` against the flat
    list by id and never walks a tree, which only works if the join is complete."""
    defects = [
        defect_for(c.id, "defect", dictionary) for c in dictionary.criteria[:3]
    ] + [defect_for("complaints", "risk", dictionary)]

    results = criteria_for(defects, dictionary)
    by_id = {d.id: d for d in defects}
    referenced: set[str] = set()

    for result in results:
        for defect_id in result.defect_ids:
            assert defect_id in by_id
            assert by_id[defect_id].criterion_id == result.id
            referenced.add(defect_id)

    assert referenced == set(by_id)


def test_earned_never_exceeds_weight_and_never_goes_negative(
    dictionary: Dictionary,
) -> None:
    for defects in every_criterion_status_combination(dictionary):
        for result in criteria_for(defects, dictionary):
            assert 0 <= result.earned <= result.weight


def test_a_defect_from_the_heavy_tier_weighs_the_same_as_one_from_the_light_tier(
    dictionary: Dictionary,
) -> None:
    """Severity is a property of the dictionary definition, not of which engine noticed
    it. A finding must not become cheaper because the cheap tier found it."""
    light = defect_for("medications", "defect", dictionary)
    heavy = Defect(
        id="t-heavy",
        code=light.code,
        criterion_id=light.criterion_id,
        severity=light.severity,
        tier="heavy",
        message="та же находка, тяжёлый уровень",
    )

    assert score_for([light], dictionary).total == score_for([heavy], dictionary).total


# --- The total ----------------------------------------------------------------


def test_a_clean_protocol_scores_one_hundred(dictionary: Dictionary) -> None:
    score = score_for([], dictionary)

    assert score.total == 100
    assert score.band == "good"


def test_a_protocol_with_two_defects_everywhere_scores_zero(dictionary: Dictionary) -> None:
    defects = [
        defect_for(c.id, "defect", dictionary, nth=n)
        for c in dictionary.criteria
        for n in (0, 1)
    ]
    score = score_for(defects, dictionary)

    assert score.total == 0
    assert score.band == "poor"


def test_more_findings_score_strictly_lower(dictionary: Dictionary) -> None:
    """The regression guard for the bug that made this rule change necessary.

    Under the previous rule a single defect zeroed its criterion outright, so the total
    saturated: a protocol with five findings and a gutted one with nine both scored 36,
    and the score stopped telling the two apart. The case leans entirely on that number
    — three bands, a dataset split evenly across them — so adding findings must keep
    moving it down until the criteria are genuinely exhausted."""
    light = [defect_for("medications", "defect", dictionary)]
    heavier = light + [defect_for("main_diagnosis", "defect", dictionary)]
    heaviest = heavier + [defect_for("examination", "defect", dictionary)]

    totals = [score_for(d, dictionary).total for d in (light, heavier, heaviest)]

    assert totals[0] > totals[1] > totals[2]
    assert totals[0] < 100


def test_the_total_is_the_sum_of_earned_points(dictionary: Dictionary) -> None:
    """The single arithmetic relationship the frontend is forbidden from recomputing —
    so it had better hold here, for every combination of verdicts."""
    for defects in every_criterion_status_combination(dictionary):
        criteria, total = score(defects, dictionary)
        assert total.total == sum(c.earned for c in criteria)


def test_the_total_stays_within_zero_and_one_hundred(dictionary: Dictionary) -> None:
    for defects in every_criterion_status_combination(dictionary):
        assert 0 <= score_for(defects, dictionary).total <= 100


def test_repeated_findings_on_one_criterion_cannot_push_the_total_below_zero(
    dictionary: Dictionary,
) -> None:
    """A criterion bottoms out at zero; it does not go on subtracting from the total for
    every extra finding. Ten dosage omissions are one broken criterion, not a negative
    score."""
    definition = next(
        d
        for d in dictionary.defects
        if d.criterion_id == "medications" and d.severity == "defect"
    )
    defects = [
        Defect(
            id=f"t-{i}",
            code=definition.code,
            criterion_id=definition.criterion_id,
            severity=definition.severity,
            tier="light",
            message="повторная находка",
        )
        for i in range(10)
    ]

    assert score_for(defects, dictionary).total == 100 - 35


def test_a_defect_whose_criterion_is_unknown_does_not_corrupt_the_total(
    dictionary: Dictionary,
) -> None:
    """The dictionary is what makes the defect list closed, but scoring still has to be
    total: an engine bug must not produce a report that fails to render. Whatever the
    policy is — ignore it, or bucket it — the seven criteria and the 0..100 range are
    not negotiable."""
    rogue = Defect(
        id="t-rogue",
        code="XXX-999",
        criterion_id="surgery",
        severity="defect",
        tier="heavy",
        message="находка по несуществующему критерию",
    )
    criteria, total = score([rogue], dictionary)

    assert [c.id for c in criteria] == [c.id for c in dictionary.criteria]
    assert 0 <= total.total <= 100


# --- Bands: the policy, as the dictionary states it ---------------------------


@pytest.mark.parametrize(
    ("total", "expected"),
    [
        (0, "poor"),
        (1, "poor"),
        (57, "poor"),
        (58, "poor"),  # top of poor, per the case deck
        (59, "medium"),  # THE gap the case deck leaves undefined — our decision
        (60, "medium"),  # bottom of medium, per the case deck
        (86, "medium"),
        (87, "medium"),  # top of medium
        (88, "good"),  # bottom of good
        (99, "good"),
        (100, "good"),
    ],
)
def test_band_boundaries(total: int, expected: str, dictionary: Dictionary) -> None:
    """Both halves at once: the shipped ranges imply `expected`, and the resolver agrees.

    If the client rules differently on the 59-point gap, this table and the `min` in
    `dictionary.json` change together — and nothing else does.
    """
    assert band_by_policy(total, dictionary) == expected
    assert resolve_band(total, dictionary) == expected


def test_bands_cover_every_score_with_no_gap_and_no_overlap(
    dictionary: Dictionary,
) -> None:
    """Proved exhaustively rather than by inspecting the ranges: 101 integers is a cheap
    enough proof, and it keeps holding if the client redraws the boundaries."""
    for total in range(101):
        assert resolve_band(total, dictionary) == band_by_policy(total, dictionary)


def test_each_band_owns_its_own_endpoints(dictionary: Dictionary) -> None:
    """This is what makes the 59-point decision a one-line edit in `dictionary.json`:
    `resolve_band` reads the ranges, it does not know the numbers."""
    for band in dictionary.bands:
        assert resolve_band(band.min, dictionary) == band.id
        assert resolve_band(band.max, dictionary) == band.id


def test_a_total_outside_the_declared_range_fails_loudly(dictionary: Dictionary) -> None:
    """Unreachable through `compute_score`, which clamps to 0..100 — so if it ever
    happens, the dictionary in hand never went through `load_dictionary` and its bands
    were never proved to cover the range. Raising says that; silently returning `poor`
    would hide a misconfigured server behind a plausible-looking score."""
    for impossible in (-5, 150):
        with pytest.raises(ValueError):
            resolve_band(impossible, dictionary)


# --- Bands: the implementation agrees with the policy -------------------------


def test_the_band_on_a_score_always_matches_the_dictionary_ranges(
    dictionary: Dictionary,
) -> None:
    """The cross-check. Every total the scorer can actually produce is compared against
    the band the shipped ranges imply for it — so a scorer with the boundaries baked in
    would fail here the moment the dictionary moved them."""
    for defects in every_criterion_status_combination(dictionary):
        result = score_for(defects, dictionary)
        assert result.band == band_by_policy(result.total, dictionary), result.total


def test_the_reachable_totals_actually_exercise_all_three_bands(
    dictionary: Dictionary,
) -> None:
    """Guards the cross-check above from passing vacuously: if every reachable total
    landed in one band, that test would prove nothing about the other two."""
    seen = {score_for(d, dictionary).band for d in every_criterion_status_combination(dictionary)}

    assert seen == {"good", "medium", "poor"}
