"""Score arithmetic and band resolution.

Scoring is the one place in the system that owns a number the user will argue about. An
engine produces defects; scoring turns them into `CriterionResult[]` and a `Score`; the
frontend renders what it is given and recomputes nothing.

THE FORMULA IS NOT A DESIGN CHOICE HERE — IT IS THE CUSTOMER'S, RECOVERED FROM DATA.
The ТЗ names the criteria and the weights but never writes the arithmetic down. It was
reconstructed numerically and it reproduces all 420 labelled protocols exactly:

    балл = 100 − Σ по критериям с дефектом:  красный → вес,  жёлтый → ceil(вес/2)
    один вычет на критерий, по ХУДШЕЙ тяжести; дефекты НЕ суммируются.

`test_the_formula_reproduces_all_420_labelled_protocols` is the load-bearing test in this
file: it drives the real scorer over the real dataset and compares against the customer's
own «Балл СКК». Everything else here is a property that test cannot localise — ordering,
totality of the criteria/defects join, band resolution.

THE BAND POLICY IS DATA, AND IT IS TESTED AS DATA. The ТЗ says 88-100 / 60-87 / <=58,
which leaves 59 covered by nothing, and `data/dictionary.json` reproduces that gap rather
than quietly closing it. Two separate things are therefore tested separately: the
*policy* the shipped ranges state, and the *implementation* agreeing with it — including
the documented fallback for the one total the policy does not cover.
"""

from __future__ import annotations

import itertools
import math
import warnings
from pathlib import Path

import pytest

from protocol_quality.contracts import (
    CriterionResult,
    Defect,
    Dictionary,
    Score,
    Severity,
)
from protocol_quality.scoring import (
    compute_score,
    deduction_for,
    resolve_band,
    score,
    score_criteria,
)
from tests import REPO_ROOT, real_dictionary


@pytest.fixture(scope="module")
def dictionary() -> Dictionary:
    return real_dictionary()


def defect_for(
    criterion_id: str, severity: Severity, dictionary: Dictionary, nth: int = 0
) -> Defect:
    """Build a finding of the requested severity using a real code from the closed
    dictionary, so a test never smuggles in a code no engine could have emitted.

    `nth` picks a different real code of the same severity, so a test can stack two
    distinct findings on one criterion — which is what the "defects do not accumulate"
    rule needs in order to be observable.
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
    with warnings.catch_warnings():
        # The 59-point gap warns by design; the warning itself is asserted separately.
        warnings.simplefilter("ignore", RuntimeWarning)
        return compute_score(defects, dictionary)


def band_by_policy(total: int, dictionary: Dictionary) -> str | None:
    """The band the dictionary's ranges imply for `total`, or None where they imply none.

    Deliberately a re-derivation from the data rather than a call into `scoring`: it is
    the reference `resolve_band` is checked against, so it must not share code with the
    thing under test. Returning None for an uncovered total is the honest answer — the
    ТЗ leaves 59 unassigned and this helper must not invent a value the data lacks.
    """
    matches = [b.id for b in dictionary.bands if b.min <= total <= b.max]
    assert len(matches) <= 1, f"{total} попадает сразу в диапазоны: {matches}"
    return matches[0] if matches else None


def every_criterion_status_combination(dictionary: Dictionary):
    """All 3^7 assignments of зелёный/жёлтый/красный across the seven criteria.

    Exhaustive because it is cheap (2187 cases) and because it is the only way to be
    sure the band cross-check below sees the whole reachable range of totals rather than
    a handful of totals someone thought to write down.
    """
    ids = [c.id for c in dictionary.criteria]
    for severities in itertools.product((None, "жёлтый", "красный"), repeat=len(ids)):
        yield [
            defect_for(cid, sev, dictionary)
            for cid, sev in zip(ids, severities)
            if sev is not None
        ]


# --- The formula, against the customer's own labelling ------------------------

DATASET = REPO_ROOT / "data" / "dataset" / "dataset.xlsx"


def labelled_protocols() -> list[tuple[str, dict[str, str], int]]:
    """The 420 train rows as (number, {criterion label: status}, score).

    Parsed here rather than imported from `research/`: this is a product test and it must
    not depend on the R&D tree, which is scratch space and may be pruned.
    """
    from openpyxl import load_workbook

    rows = list(
        load_workbook(DATASET, data_only=True, read_only=True)["Датасет"].iter_rows(
            values_only=True
        )
    )
    index = {str(name).strip(): i for i, name in enumerate(rows[0]) if name}

    out: list[tuple[str, dict[str, str], int]] = []
    for row in rows[1:]:
        if row[index["split"]] != "train":
            continue
        statuses: dict[str, str] = {}
        for line in str(row[index["Статусы (эталон)"]] or "").splitlines():
            name, _, status = line.rpartition(":")
            if name.strip() and status.strip() in ("зелёный", "жёлтый", "красный"):
                statuses[name.strip()] = status.strip()
        out.append((str(row[index["№"]]), statuses, int(row[index["Балл СКК"]])))
    return out


@pytest.mark.skipif(not DATASET.exists(), reason="датасет заказчика не приложен")
def test_the_formula_reproduces_all_420_labelled_protocols(dictionary: Dictionary) -> None:
    """THE test for this module. 420 protocols, 420 exact matches, no tolerance.

    The customer shipped statuses AND a score for every train row without ever writing
    the arithmetic between them. If this passes, our arithmetic is theirs. If it fails,
    the formula is wrong — not the fixture, not the tolerance.
    """
    protocols = labelled_protocols()
    assert len(protocols) == 420, f"ожидалось 420 размеченных протоколов, найдено {len(protocols)}"

    mismatches = []
    for number, statuses, expected in protocols:
        total = 100 - sum(
            deduction_for(statuses.get(c.label, "зелёный"), c.weight)
            for c in dictionary.criteria
        )
        if total != expected:
            mismatches.append((number, total, expected))

    assert not mismatches, f"расхождения (протокол, наш балл, эталон): {mismatches[:10]}"


@pytest.mark.skipif(not DATASET.exists(), reason="датасет заказчика не приложен")
def test_rounding_down_would_break_most_of_those_protocols(dictionary: Dictionary) -> None:
    """Guards the one genuinely arbitrary-looking decision in the formula.

    `ceil` is not a stylistic preference: floor reproduces 115 of the 420 rows. Without
    this test, a future reader could "simplify" `math.ceil(weight / 2)` to `weight // 2`
    and the suite above would be the only thing between that and a wrong score, with no
    explanation of why it failed.
    """
    agreements = 0
    for _, statuses, expected in labelled_protocols():
        total = 100
        for criterion in dictionary.criteria:
            status = statuses.get(criterion.label, "зелёный")
            if status == "красный":
                total -= criterion.weight
            elif status == "жёлтый":
                total -= math.floor(criterion.weight / 2)
        agreements += total == expected

    assert agreements < 200, (
        "floor(вес/2) внезапно совпал с эталоном — формула или данные изменились, "
        "проверь заново, какое округление верно"
    )


def test_the_deduction_table_is_exactly_the_spec(dictionary: Dictionary) -> None:
    """Weight by weight, both severities, spelled out. The seven weights are fixed by the
    customer, so this table can be written down in full rather than described."""
    expected = {
        35: (35, 18),
        28: (28, 14),
        11: (11, 6),
        8: (8, 4),
        7: (7, 4),
        4: (4, 2),
    }
    for criterion in dictionary.criteria:
        red, yellow = expected[criterion.weight]
        assert deduction_for("красный", criterion.weight) == red
        assert deduction_for("жёлтый", criterion.weight) == yellow
        assert deduction_for("зелёный", criterion.weight) == 0


def test_an_unrecognised_severity_costs_nothing(dictionary: Dictionary) -> None:
    """A finding the vocabulary does not describe must not silently move a number the
    user will argue about."""
    assert deduction_for("оранжевый", 35) == 0
    assert deduction_for("", 35) == 0


# --- The weight invariant -----------------------------------------------------


def test_criterion_weights_sum_to_exactly_one_hundred(dictionary: Dictionary) -> None:
    """The whole score is expressible as "points out of 100" only because of this. If it
    ever fails, every earned/weight ratio in the UI becomes a lie."""
    assert sum(c.weight for c in dictionary.criteria) == 100


def test_there_are_exactly_seven_criteria(dictionary: Dictionary) -> None:
    """The criteria set is closed and fixed at 7 by the ТЗ."""
    assert len(dictionary.criteria) == 7


def test_the_criteria_are_the_ones_the_reference_names(dictionary: Dictionary) -> None:
    """Names are data: they key the §6 output and are matched literally against the
    customer's labelling. «Анамнез текущего заболевания» in particular — the shorter
    «Анамнез заболевания» this product used to carry matched nothing."""
    assert [c.label for c in dictionary.criteria] == [
        "Лекарственные средства",
        "Основной диагноз",
        "Осмотр",
        "Анамнез текущего заболевания",
        "Лабораторные исследования",
        "Инструментальные исследования",
        "Жалобы",
    ]


# --- All seven criteria, always, in order -------------------------------------


def test_a_clean_protocol_still_reports_all_seven_criteria(dictionary: Dictionary) -> None:
    """An empty green row is information — "this was checked and it is fine". §6 of the
    ТЗ requires all seven unconditionally, and a report that omitted the green ones would
    leave the specialist unable to tell "checked, fine" from "not checked"."""
    results = criteria_for([], dictionary)

    assert len(results) == 7
    assert all(r.status == "зелёный" for r in results)
    assert all(tuple(r.defect_ids) == () for r in results)


def test_criteria_come_back_in_dictionary_order(dictionary: Dictionary) -> None:
    """The dictionary is already sorted by descending weight, so the client renders the
    list as received and never sorts. Ordering is therefore a contract, not a detail."""
    expected = [c.id for c in dictionary.criteria]

    for defects in (
        [],
        [defect_for("complaints", "красный", dictionary)],
        [
            defect_for("lab", "красный", dictionary),
            defect_for("medications", "жёлтый", dictionary),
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


def test_a_red_defect_costs_the_whole_criterion(dictionary: Dictionary) -> None:
    for criterion in dictionary.criteria:
        if not any(
            d.criterion_id == criterion.id and d.severity == "красный"
            for d in dictionary.defects
        ):
            continue

        result = next(
            r
            for r in criteria_for([defect_for(criterion.id, "красный", dictionary)], dictionary)
            if r.id == criterion.id
        )

        assert result.status == "красный"
        assert result.earned == 0


def test_a_yellow_defect_costs_half_the_criterion_rounded_up(
    dictionary: Dictionary,
) -> None:
    for criterion in dictionary.criteria:
        if not any(
            d.criterion_id == criterion.id and d.severity == "жёлтый"
            for d in dictionary.defects
        ):
            continue

        result = next(
            r
            for r in criteria_for([defect_for(criterion.id, "жёлтый", dictionary)], dictionary)
            if r.id == criterion.id
        )

        assert result.status == "жёлтый"
        assert result.earned == criterion.weight - math.ceil(criterion.weight / 2)


def test_defects_on_one_criterion_do_not_accumulate(dictionary: Dictionary) -> None:
    """THE rule that separates this formula from the one it replaced.

    A criterion is charged once, for its worst defect. Three yellow findings on
    Лекарственные средства cost 18 points, not 54 — the customer's own labelling scores
    it that way, and the earlier accumulating implementation reproduced 0 of 420 rows.
    All three findings are still REPORTED; only one is CHARGED.
    """
    one = criteria_for([defect_for("medications", "жёлтый", dictionary)], dictionary)
    three = criteria_for(
        [defect_for("medications", "жёлтый", dictionary, nth=n) for n in range(3)],
        dictionary,
    )

    lone = next(r for r in one if r.id == "medications")
    stacked = next(r for r in three if r.id == "medications")

    assert stacked.earned == lone.earned == 35 - 18
    assert len(stacked.defect_ids) == 3, "все находки должны попасть в отчёт"


def test_a_red_defect_outranks_a_yellow_one_on_the_same_criterion(
    dictionary: Dictionary,
) -> None:
    """Status is the WORST finding present, not the first or the last one — and the
    deduction follows the status, so adding a yellow to a red changes nothing."""
    both = criteria_for(
        [
            defect_for("main_diagnosis", "жёлтый", dictionary),
            defect_for("main_diagnosis", "красный", dictionary),
        ],
        dictionary,
    )
    red_only = criteria_for([defect_for("main_diagnosis", "красный", dictionary)], dictionary)

    mixed = next(r for r in both if r.id == "main_diagnosis")
    lone_red = next(r for r in red_only if r.id == "main_diagnosis")

    assert mixed.status == "красный"
    assert mixed.earned == lone_red.earned == 0


def test_the_order_findings_arrive_in_does_not_change_the_status(
    dictionary: Dictionary,
) -> None:
    """"Worst wins" must not degrade into "last wins" — the two agree on the fixture
    above only because the red happens to come second."""
    forwards = criteria_for(
        [
            defect_for("main_diagnosis", "красный", dictionary),
            defect_for("main_diagnosis", "жёлтый", dictionary),
        ],
        dictionary,
    )
    assert next(r for r in forwards if r.id == "main_diagnosis").status == "красный"


def test_a_defect_does_not_leak_into_other_criteria(dictionary: Dictionary) -> None:
    defects = [defect_for("lab", "красный", dictionary)]
    results = {r.id: r for r in criteria_for(defects, dictionary)}

    assert results["lab"].status == "красный"
    for other in results.values():
        if other.id != "lab":
            assert other.status == "зелёный"
            assert other.earned == other.weight


def test_every_defect_id_is_listed_against_its_criterion(dictionary: Dictionary) -> None:
    """`defect_ids` is how the flat `defects` list is joined back to the nested criteria
    rows. If an id goes missing here, the UI silently drops a finding."""
    defects = [
        defect_for("medications", "красный", dictionary),
        defect_for("medications", "жёлтый", dictionary),
        defect_for("complaints", "красный", dictionary),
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
        defect_for(c.id, "красный", dictionary) for c in dictionary.criteria[:3]
    ] + [defect_for("complaints", "жёлтый", dictionary)]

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
    light = defect_for("medications", "красный", dictionary)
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
    result = score_for([], dictionary)

    assert result.total == 100
    assert result.band == "good"


def test_a_red_defect_on_every_criterion_scores_zero(dictionary: Dictionary) -> None:
    defects = [defect_for(c.id, "красный", dictionary) for c in dictionary.criteria]
    result = score_for(defects, dictionary)

    assert result.total == 0
    assert result.band == "poor"


def test_a_yellow_defect_on_every_criterion_scores_by_the_table(
    dictionary: Dictionary,
) -> None:
    """100 − (18 + 14 + 6 + 4 + 4 + 4 + 2). Written out because it is the single number
    that would move if anyone changed the rounding."""
    defects = [defect_for(c.id, "жёлтый", dictionary) for c in dictionary.criteria]

    assert score_for(defects, dictionary).total == 100 - 52


def test_findings_on_more_criteria_score_strictly_lower(dictionary: Dictionary) -> None:
    """Breadth moves the score; depth does not. Adding a finding on a fresh criterion
    must cost points, which is what keeps the total spread across three bands."""
    light = [defect_for("medications", "жёлтый", dictionary)]
    heavier = light + [defect_for("main_diagnosis", "жёлтый", dictionary)]
    heaviest = heavier + [defect_for("examination", "жёлтый", dictionary)]

    totals = [score_for(d, dictionary).total for d in (light, heavier, heaviest)]

    assert totals[0] > totals[1] > totals[2]
    assert totals[0] < 100


def test_the_total_is_the_sum_of_earned_points(dictionary: Dictionary) -> None:
    """The single arithmetic relationship the frontend is forbidden from recomputing —
    so it had better hold here, for every combination of verdicts."""
    for defects in every_criterion_status_combination(dictionary):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            criteria, total = score(defects, dictionary)
        assert total.total == sum(c.earned for c in criteria)


def test_the_total_stays_within_zero_and_one_hundred(dictionary: Dictionary) -> None:
    for defects in every_criterion_status_combination(dictionary):
        assert 0 <= score_for(defects, dictionary).total <= 100


def test_repeated_findings_on_one_criterion_cannot_push_the_total_below_zero(
    dictionary: Dictionary,
) -> None:
    """Ten dosage omissions are one broken criterion, not a negative score."""
    definition = next(
        d
        for d in dictionary.defects
        if d.criterion_id == "medications" and d.severity == "красный"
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
        severity="красный",
        tier="heavy",
        message="находка по несуществующему критерию",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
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
        (58, "poor"),  # top of poor, per the ТЗ
        (60, "medium"),  # bottom of medium, per the ТЗ
        (86, "medium"),
        (87, "medium"),  # top of medium
        (88, "good"),  # bottom of good
        (99, "good"),
        (100, "good"),
    ],
)
def test_band_boundaries(total: int, expected: str, dictionary: Dictionary) -> None:
    """Both halves at once: the shipped ranges imply `expected`, and the resolver agrees.

    59 is absent from this table on purpose — it has its own test below, because the ТЗ
    does not cover it and pretending otherwise here would bury the question.
    """
    assert band_by_policy(total, dictionary) == expected
    assert resolve_band(total, dictionary) == expected


def test_fifty_nine_is_covered_by_no_band_and_says_so(dictionary: Dictionary) -> None:
    """THE OPEN QUESTION, pinned down.

    The ТЗ's ranges are 88-100 / 60-87 / <=58; 59 falls between two of them and is
    reachable (Лекарственные средства красный -35 plus Осмотр жёлтый -6). The dictionary
    keeps the gap rather than inventing coverage, so `resolve_band` has to answer
    something: the nearest band, ties to the LOWER one — a QC tool that guesses should
    guess against the document, never in its favour. It warns while doing it.

    When the customer rules on this, `dictionary.json` changes by one number and this
    test becomes a boundary case in the table above.
    """
    assert band_by_policy(59, dictionary) is None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve_band(59, dictionary) == "poor"

    assert len(caught) == 1
    assert "59" in str(caught[0].message)


def test_fifty_nine_is_actually_reachable(dictionary: Dictionary) -> None:
    """Guards the test above from being about a hypothetical. If the weights ever change
    so that 59 becomes unreachable, the gap stops mattering and someone should know."""
    defects = [
        defect_for("medications", "красный", dictionary),
        defect_for("examination", "жёлтый", dictionary),
    ]

    assert score_for(defects, dictionary).total == 59


def test_bands_agree_with_the_resolver_everywhere_they_are_defined(
    dictionary: Dictionary,
) -> None:
    """Proved exhaustively rather than by inspecting the ranges: 101 integers is a cheap
    enough proof, and it keeps holding if the customer redraws the boundaries."""
    for total in range(101):
        expected = band_by_policy(total, dictionary)
        if expected is None:
            continue
        assert resolve_band(total, dictionary) == expected


def test_the_ranges_never_overlap(dictionary: Dictionary) -> None:
    """A gap is an open question; an overlap is a contradiction. Only one of the two is
    tolerated anywhere in this system."""
    for total in range(101):
        matches = [b.id for b in dictionary.bands if b.min <= total <= b.max]
        assert len(matches) <= 1, f"{total}: {matches}"


def test_each_band_owns_its_own_endpoints(dictionary: Dictionary) -> None:
    """This is what makes the 59-point decision a one-line edit in `dictionary.json`:
    `resolve_band` reads the ranges, it does not know the numbers."""
    for band in dictionary.bands:
        assert resolve_band(band.min, dictionary) == band.id
        assert resolve_band(band.max, dictionary) == band.id


def test_a_total_outside_the_declared_range_warns_and_still_grades(
    dictionary: Dictionary,
) -> None:
    """Unreachable through `compute_score`, which clamps to 0..100. If it ever happens,
    the caller gets the nearest band and a warning rather than an exception: refusing to
    grade a protocol the engine successfully analysed is a worse answer than grading it
    conservatively, and the warning is what stops it being silent."""
    for impossible, expected in ((-5, "poor"), (150, "good")):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert resolve_band(impossible, dictionary) == expected
        assert len(caught) == 1


# --- Bands: the implementation agrees with the policy -------------------------


def test_the_band_on_a_score_always_matches_the_dictionary_ranges(
    dictionary: Dictionary,
) -> None:
    """The cross-check. Every total the scorer can actually produce is compared against
    the band the shipped ranges imply for it — so a scorer with the boundaries baked in
    would fail here the moment the dictionary moved them."""
    for defects in every_criterion_status_combination(dictionary):
        result = score_for(defects, dictionary)
        expected = band_by_policy(result.total, dictionary)
        if expected is None:
            continue
        assert result.band == expected, result.total


def test_the_reachable_totals_actually_exercise_all_three_bands(
    dictionary: Dictionary,
) -> None:
    """Guards the cross-check above from passing vacuously: if every reachable total
    landed in one band, that test would prove nothing about the other two."""
    seen = {
        score_for(d, dictionary).band for d in every_criterion_status_combination(dictionary)
    }

    assert seen == {"good", "medium", "poor"}
