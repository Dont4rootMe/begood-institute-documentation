"""Loading and validating the closed vocabulary.

`data/dictionary.json` is the single source of truth for what the engine is allowed to
say: seven criteria, three statuses, three bands, and a fixed list of defect codes.
Everything downstream — scoring, the sidebar, the defect chips, the colour of a row —
reads from it. A broken dictionary is therefore not a small bug: it is a system that
silently grades wrong.

So the file is validated on load, and the validator is required to *name the problem*.
"Invalid dictionary" sends the reader back to a 200-line JSON file with no lead; "вес
критериев в сумме даёт 99, ожидается 100" is a fix. Each negative test below asserts
both that loading fails and that the message identifies the offending value.

The bad dictionaries are synthesised in-test from a copy of the real one, so the only
difference from a valid document is the single fault under examination.

ONE FAULT ONLY WARNS: a hole in band coverage. The ТЗ's own ranges leave 59 uncovered
and the shipped file reproduces them faithfully, so raising would mean the real
dictionary cannot load. That warning is asserted explicitly in one test and filtered
everywhere else, so it neither disappears nor drowns the run.
"""

from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path
from typing import Any

import pytest

from protocol_quality.contracts import SCHEMA_VERSION
from protocol_quality.dictionary import (
    DictionaryError,
    load_dictionary,
    parse_dictionary,
)
from tests import DATA_DIR, real_dictionary_raw

REAL_DICTIONARY_PATH = DATA_DIR / "dictionary.json"

#: The shipped dictionary warns about the 59-point gap on every load, by design.
pytestmark = pytest.mark.filterwarnings("ignore:.*разрыв.*:RuntimeWarning")


def write_dictionary(tmp_path: Path, raw: dict[str, Any]) -> Path:
    path = tmp_path / "dictionary.json"
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    return path


def assert_names_the_problem(message: str, *candidates: str) -> None:
    """The message must contain at least one token that points at the actual fault.

    Written as "any of these substrings" rather than an exact string so the validator's
    wording stays free to improve, while the requirement that it be *specific* is still
    enforced.
    """
    assert any(c.lower() in message.lower() for c in candidates), (
        f"сообщение об ошибке не называет проблему: {message!r}; "
        f"ожидалось упоминание одного из {candidates}"
    )


# --- The real file ------------------------------------------------------------


def test_the_shipped_dictionary_loads() -> None:
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)

    assert dictionary.schema_version == SCHEMA_VERSION
    assert len(dictionary.criteria) == 7
    assert len(dictionary.statuses) == 3
    assert len(dictionary.bands) == 3
    assert dictionary.defects


def test_the_shipped_dictionary_carries_the_seven_weighted_criteria() -> None:
    """The weights are fixed by the case; they are asserted literally here because a
    typo in one of them is otherwise invisible and silently regrades every protocol."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    weights = {c.id: c.weight for c in dictionary.criteria}

    assert weights == {
        "medications": 35,
        "main_diagnosis": 28,
        "examination": 11,
        "anamnesis": 8,
        "lab": 7,
        "instrumental": 7,
        "complaints": 4,
    }
    assert sum(weights.values()) == 100


def test_the_shipped_dictionary_is_ordered_by_descending_weight() -> None:
    """`order` exists so the client renders the list as received. It has to agree with
    the weights, or the sidebar reads as arbitrary."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)

    assert [c.order for c in dictionary.criteria] == list(range(1, 8))
    weights = [c.weight for c in dictionary.criteria]
    assert weights == sorted(weights, reverse=True)


def test_the_shipped_statuses_are_exactly_the_three_closed_ones() -> None:
    """The ids are the Russian colour words because §6 of the ТЗ emits them literally.
    «жёлтый» carries ё — the reference справочник and the labelled dataset both spell it
    that way, and both are compared as strings."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    assert [s.id for s in dictionary.statuses] == ["зелёный", "жёлтый", "красный"]


def test_every_shipped_defect_belongs_to_a_known_criterion() -> None:
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    known = {c.id for c in dictionary.criteria}

    for defect in dictionary.defects:
        assert defect.criterion_id in known, defect.code


def test_every_shipped_defect_code_is_unique() -> None:
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    codes = [d.code for d in dictionary.defects]
    assert len(codes) == len(set(codes))


def test_every_shipped_defect_severity_is_yellow_or_red() -> None:
    """A defect definition is never «зелёный» — the *absence* of defects is what makes a
    criterion green."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    assert {d.severity for d in dictionary.defects} <= {"жёлтый", "красный"}


def test_the_shipped_dictionary_holds_all_sixty_four_formulations() -> None:
    """62 from the reference справочник plus the 2 the dataset uses and the справочник
    omits. The count is asserted literally because the dictionary is CLOSED: a missing
    entry means an engine can find a defect it is not allowed to report."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    by_source: dict[str, int] = {}
    for defect in dictionary.defects:
        by_source[defect.source] = by_source.get(defect.source, 0) + 1

    assert len(dictionary.defects) == 64
    assert by_source == {"reference": 62, "dataset_only": 2}


def test_the_two_dataset_only_formulations_are_present_and_yellow() -> None:
    """These appear 54 times across the train split but nowhere in the справочник the
    customer shipped beside it. The discrepancy is a question for the customer; until it
    is answered the engine cannot reproduce the labelling without them, so they are in
    the dictionary and flagged rather than silently merged with the reference entries.

    «жёлтый» is not a guess: in all 54 rows the status of Лекарственные средства is
    жёлтый.
    """
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    extra = {d.label: d for d in dictionary.defects if d.source == "dataset_only"}

    assert set(extra) == {
        "Лекарственные средства: Продолжительность курса указана не для всех препаратов.",
        "Лекарственные средства: Кратность приёма указана некорректно/не указана "
        "для части препаратов.",
    }
    for defect in extra.values():
        assert defect.severity == "жёлтый"
        assert defect.criterion_id == "medications"


def test_the_formulations_are_verbatim_including_the_typo() -> None:
    """The formulations are compared against the customer's labelling AS STRINGS, so
    every character is load-bearing. Entry 62 genuinely has no space after its colon.
    Tidying it would look like a fix and would cost real matches — hence a test that
    fails the moment someone "corrects" it."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    by_code = {d.code: d for d in dictionary.defects}

    assert by_code["D62"].label == (
        "Жалобы:Отсутствие, либо скудное описание жалоб/анамнеза, нет детализации, "
        "не указана длительность заболевания"
    )
    assert by_code["D01"].label == (
        "Основной диагноз: Основной диагноз сформулирован некорректно."
    )


def test_every_shipped_formulation_is_unique() -> None:
    """The formulation is what identifies a defect in the §6 output. Two codes sharing
    one would be indistinguishable to anyone reading the report."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    labels = [d.label for d in dictionary.defects]

    assert len(labels) == len(set(labels))


def test_every_shipped_formulation_is_prefixed_with_its_criterion() -> None:
    """The customer writes them as «Критерий: текст», and the §6 output reproduces them
    whole. A formulation filed under the wrong criterion would render under one heading
    while announcing another."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    label_of = {c.id: c.label for c in dictionary.criteria}

    for defect in dictionary.defects:
        expected = label_of[defect.criterion_id]
        assert defect.label.startswith(expected), defect.code


def test_the_shipped_criteria_carry_the_customers_own_codes() -> None:
    """101-112 from the «Критерии и веса» sheet. They are how the medical side refers to
    a criterion, so they travel with it rather than living in a lookup table."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)

    assert {c.id: c.code for c in dictionary.criteria} == {
        "medications": "112",
        "main_diagnosis": "107",
        "examination": "106",
        "anamnesis": "102",
        "lab": "109",
        "instrumental": "110",
        "complaints": "101",
    }


def test_every_shipped_criterion_has_at_least_one_defect_code() -> None:
    """A criterion with no way to fail cannot be graded anything but norm, which would
    make its weight dead points."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    covered = {d.criterion_id for d in dictionary.defects}

    for criterion in dictionary.criteria:
        assert criterion.id in covered, criterion.id


def test_the_shipped_bands_cover_every_score_except_the_one_the_tz_forgot() -> None:
    """59 and only 59 is uncovered, and nothing is ever covered twice.

    The ТЗ says 88-100 / 60-87 / <=58. Those ranges do not meet, and `dictionary.json`
    reproduces them exactly rather than closing the hole, because closing it would be
    answering a question that belongs to the customer. Pinning the gap to precisely one
    value is what keeps that honest: if a boundary ever drifts, this fails.
    """
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)

    uncovered = []
    for total in range(101):
        matches = [b.id for b in dictionary.bands if b.min <= total <= b.max]
        assert len(matches) <= 1, f"{total}: {matches}"
        if not matches:
            uncovered.append(total)

    assert uncovered == [59]


def test_the_shipped_bands_are_the_tz_ranges_verbatim() -> None:
    """Asserted literally so the numbers cannot drift silently, and so that the day the
    customer rules on 59 there is exactly one place to change alongside the JSON."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    ranges = {b.id: (b.min, b.max, b.label) for b in dictionary.bands}

    assert ranges == {
        "good": (88, 100, "хороший"),
        "medium": (60, 87, "средний"),
        "poor": (0, 58, "плохой"),
    }


def test_the_band_labels_are_the_words_the_tz_puts_under_uroven() -> None:
    """§6 requires `"уровень": "плохой"` — lowercase, exactly the word the dataset's
    «Оценка СКК» column uses. `label` is emitted as-is, so there is no latin→Russian
    mapping table anywhere downstream to fall out of step."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)

    assert {b.label for b in dictionary.bands} == {"хороший", "средний", "плохой"}


def test_loading_a_dictionary_with_a_gap_warns_and_names_the_value() -> None:
    """The gap must be survivable but never silent — a validator that swallowed it would
    let a real, accidental hole ship unnoticed.

    Goes through `parse_dictionary` rather than `load_dictionary`: the loader caches by
    file identity, so whether a warning fires would otherwise depend on which test ran
    first.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parse_dictionary(real_dictionary_raw())

    gap_warnings = [w for w in caught if "разрыв" in str(w.message)]
    assert len(gap_warnings) == 1
    assert "59" in str(gap_warnings[0].message)


def test_loading_is_a_round_trip() -> None:
    """`to_dict` must reproduce the file it was parsed from, key for key. The dictionary
    is echoed back to the client at bootstrap, so a lossy parse would ship a different
    vocabulary than the one on disk.

    The `_note*` keys are editorial comments on the file, not part of the vocabulary, so
    they are excluded here — `DictionaryModel` is what proves they survive to the wire.
    """
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    raw = {k: v for k, v in real_dictionary_raw().items() if not k.startswith("_")}

    assert dictionary.to_dict() == raw


# --- Synthesised faults -------------------------------------------------------


def test_weights_that_do_not_sum_to_one_hundred_are_rejected(tmp_path: Path) -> None:
    raw = copy.deepcopy(real_dictionary_raw())
    raw["criteria"][0]["weight"] = 34  # 35 -> 34, so the total is 99

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(str(excinfo.value), "99", "вес", "weight", "100")


def test_a_wider_gap_between_bands_warns_and_names_the_whole_run(tmp_path: Path) -> None:
    """A gap is tolerated, but the message has to be actionable: a hole from 50 to 59 is
    a different problem from the ТЗ's single missing point, and "разрыв" alone would not
    tell them apart. The validator collapses runs, so the message says `50-59`."""
    raw = copy.deepcopy(real_dictionary_raw())
    for band in raw["bands"]:
        if band["id"] == "poor":
            band["max"] = 49

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_dictionary(write_dictionary(tmp_path, raw))

    assert len(caught) == 1
    assert_names_the_problem(str(caught[0].message), "50-59")


def test_overlapping_bands_are_rejected(tmp_path: Path) -> None:
    """`medium` stretched up to 90 overlaps `good`, so 88-90 resolves to whichever band
    the implementation happens to check first."""
    raw = copy.deepcopy(real_dictionary_raw())
    for band in raw["bands"]:
        if band["id"] == "medium":
            band["max"] = 90

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(
        str(excinfo.value), "пересек", "overlap", "medium", "good", "88"
    )


def test_an_inverted_band_range_is_rejected(tmp_path: Path) -> None:
    raw = copy.deepcopy(real_dictionary_raw())
    for band in raw["bands"]:
        if band["id"] == "good":
            band["min"], band["max"] = 100, 88

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(str(excinfo.value), "good", "min", "max", "диапазон")


def test_a_defect_pointing_at_an_unknown_criterion_is_rejected(tmp_path: Path) -> None:
    """The dictionary is what makes the defect list *closed*. A code bound to a
    criterion that does not exist would score against nothing and vanish from the
    report without a trace."""
    raw = copy.deepcopy(real_dictionary_raw())
    raw["defects"][0]["criterion_id"] = "surgery"

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(str(excinfo.value), "surgery", raw["defects"][0]["code"])


def test_duplicate_defect_codes_are_rejected(tmp_path: Path) -> None:
    """Codes are the join key between an engine's output and the dictionary. Two
    definitions for one code means the label and severity a finding gets depend on
    iteration order."""
    raw = copy.deepcopy(real_dictionary_raw())
    duplicate = copy.deepcopy(raw["defects"][0])
    duplicate["label"] = "Другая формулировка того же кода"
    raw["defects"].append(duplicate)

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(str(excinfo.value), duplicate["code"], "дубл", "duplicate")


def test_duplicate_defect_formulations_are_rejected(tmp_path: Path) -> None:
    """Distinct codes, identical wording. Nothing downstream could tell the two apart:
    the report shows the formulation, not the code, so one of them would be invisible."""
    raw = copy.deepcopy(real_dictionary_raw())
    clone = copy.deepcopy(raw["defects"][0])
    clone["code"] = "D99"
    raw["defects"].append(clone)

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(str(excinfo.value), "D99", "формулировк", "одинаков")


def test_an_unknown_defect_source_is_rejected(tmp_path: Path) -> None:
    """`source` records whether a formulation came from the справочник or only from the
    dataset. A third value would mean someone invented a provenance nobody agreed on."""
    raw = copy.deepcopy(real_dictionary_raw())
    raw["defects"][0]["source"] = "придумал сам"

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(
        str(excinfo.value), "source", "источник", raw["defects"][0]["code"]
    )


def test_a_criterion_without_the_customers_code_is_rejected(tmp_path: Path) -> None:
    raw = copy.deepcopy(real_dictionary_raw())
    raw["criteria"][0]["code"] = ""

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(str(excinfo.value), "код", "code", raw["criteria"][0]["id"])


def test_a_dictionary_with_the_wrong_number_of_criteria_is_rejected(
    tmp_path: Path,
) -> None:
    """Seven is fixed by the ТЗ. Six would silently drop a whole section of the protocol
    from grading while the weights still summed to 100 for the rest."""
    raw = copy.deepcopy(real_dictionary_raw())
    dropped = raw["criteria"].pop()
    # Keep the weights summing to 100, so the failure is unambiguously about the count.
    raw["criteria"][0]["weight"] += dropped["weight"]
    raw["defects"] = [
        d for d in raw["defects"] if d["criterion_id"] != dropped["id"]
    ]

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(str(excinfo.value), "критериев", "7", "ожидается")


def test_duplicate_criterion_labels_are_rejected(tmp_path: Path) -> None:
    """Criterion names key the «критерии» object in the §6 output. Two the same would
    collapse into one key and lose a row on the way out."""
    raw = copy.deepcopy(real_dictionary_raw())
    raw["criteria"][1]["label"] = raw["criteria"][0]["label"]

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(
        str(excinfo.value), raw["criteria"][0]["label"], "дубл", "названи"
    )


def test_duplicate_criterion_ids_are_rejected(tmp_path: Path) -> None:
    raw = copy.deepcopy(real_dictionary_raw())
    raw["criteria"][1]["id"] = raw["criteria"][0]["id"]

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(
        str(excinfo.value), raw["criteria"][0]["id"], "дубл", "duplicate"
    )


def test_an_unknown_severity_is_rejected(tmp_path: Path) -> None:
    raw = copy.deepcopy(real_dictionary_raw())
    raw["defects"][0]["severity"] = "norm"

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(
        str(excinfo.value), "norm", "severity", "серьёзност", raw["defects"][0]["code"]
    )


def test_an_unknown_band_id_is_rejected(tmp_path: Path) -> None:
    raw = copy.deepcopy(real_dictionary_raw())
    raw["bands"][0]["id"] = "excellent"

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(str(excinfo.value), "excellent", "band", "диапазон")


def test_a_missing_top_level_key_is_rejected(tmp_path: Path) -> None:
    raw = copy.deepcopy(real_dictionary_raw())
    del raw["bands"]

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(str(excinfo.value), "bands", "диапазон")


def test_malformed_json_is_rejected_as_a_dictionary_error(tmp_path: Path) -> None:
    """Wrapped, not leaked as a raw `json.JSONDecodeError`: callers handle one failure
    type for "the vocabulary is unusable" regardless of how it broke."""
    path = tmp_path / "dictionary.json"
    path.write_text('{"schema_version": 1, "criteria": [', encoding="utf-8")

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(path)

    assert_names_the_problem(str(excinfo.value), str(path.name), "json")


def test_a_missing_file_is_rejected_as_a_dictionary_error(tmp_path: Path) -> None:
    missing = tmp_path / "nope" / "dictionary.json"

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(missing)

    assert_names_the_problem(str(excinfo.value), "dictionary.json", "не найден", "not found")
