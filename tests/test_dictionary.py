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
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from protocol_quality.contracts import SCHEMA_VERSION
from protocol_quality.dictionary import DictionaryError, load_dictionary
from tests import DATA_DIR, real_dictionary_raw

REAL_DICTIONARY_PATH = DATA_DIR / "dictionary.json"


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
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    assert [s.id for s in dictionary.statuses] == ["norm", "risk", "defect"]


def test_every_shipped_defect_belongs_to_a_known_criterion() -> None:
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    known = {c.id for c in dictionary.criteria}

    for defect in dictionary.defects:
        assert defect.criterion_id in known, defect.code


def test_every_shipped_defect_code_is_unique() -> None:
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    codes = [d.code for d in dictionary.defects]
    assert len(codes) == len(set(codes))


def test_every_shipped_defect_severity_is_risk_or_defect() -> None:
    """A defect definition is never `norm` — the *absence* of defects is what makes a
    criterion norm."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    assert {d.severity for d in dictionary.defects} <= {"risk", "defect"}


def test_every_shipped_criterion_has_at_least_one_defect_code() -> None:
    """A criterion with no way to fail cannot be graded anything but norm, which would
    make its weight dead points."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    covered = {d.criterion_id for d in dictionary.defects}

    for criterion in dictionary.criteria:
        assert criterion.id in covered, criterion.id


def test_the_shipped_bands_cover_every_score_exactly_once() -> None:
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)

    for total in range(101):
        matches = [b.id for b in dictionary.bands if b.min <= total <= b.max]
        assert len(matches) == 1, f"{total}: {matches}"


def test_the_shipped_dictionary_assigns_fifty_nine_to_medium() -> None:
    """The case deck says 88-100 / 60-87 / <=58, leaving 59 undefined. We provisionally
    resolve it to `medium`; this test exists so that the decision is visible and is
    changed deliberately rather than drifting."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    medium = next(b for b in dictionary.bands if b.id == "medium")
    assert medium.min == 59


def test_loading_is_a_round_trip() -> None:
    """`to_dict` must reproduce the file it was parsed from, key for key. The dictionary
    is echoed back to the client at bootstrap, so a lossy parse would ship a different
    vocabulary than the one on disk."""
    dictionary = load_dictionary(REAL_DICTIONARY_PATH)
    assert dictionary.to_dict() == real_dictionary_raw()


# --- Synthesised faults -------------------------------------------------------


def test_weights_that_do_not_sum_to_one_hundred_are_rejected(tmp_path: Path) -> None:
    raw = copy.deepcopy(real_dictionary_raw())
    raw["criteria"][0]["weight"] = 34  # 35 -> 34, so the total is 99

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(str(excinfo.value), "99", "вес", "weight", "100")


def test_a_gap_between_bands_is_rejected(tmp_path: Path) -> None:
    """59 uncovered: `poor` ends at 58 and `medium` starts at 60. A protocol scoring 59
    would have no band at all, and the UI has no way to render that."""
    raw = copy.deepcopy(real_dictionary_raw())
    for band in raw["bands"]:
        if band["id"] == "medium":
            band["min"] = 60

    with pytest.raises(DictionaryError) as excinfo:
        load_dictionary(write_dictionary(tmp_path, raw))

    assert_names_the_problem(str(excinfo.value), "59", "разрыв", "gap", "не покрыт")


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
