"""Anchor path resolution and offset arithmetic.

The highest-value suite in the project. An anchor is the one piece of the contract that
carries *positional* information across the engine boundary, and positional information
is the kind that goes wrong quietly: an off-by-one produces a highlight that is merely
one character wide of the truth, which no reviewer notices in a demo and every user
notices in production.

Three properties are worth pinning down:

  1. `resolve_path` addresses exactly the values the contract says it addresses, and
     nothing else. A path that names a row that does not exist must resolve to nothing
     rather than to a neighbouring row.
  2. `make_anchor` computes offsets against the real string, so that
     `value[start:end] == quote` holds by construction rather than by the caller's
     arithmetic.
  3. `verify_anchor` reports False once the text has shifted. This is what lets the UI
     fall back to a quote search instead of painting a highlight over the wrong words —
     the single behaviour that keeps a stale defect chip from lying to a doctor.
"""

from __future__ import annotations

import pytest

from protocol_quality.anchors import (
    AnchorPathError,
    make_anchor,
    resolve_path,
    verify_anchor,
)
from protocol_quality.contracts import Anchor

# A miniature protocol covering all three addressing modes: a scalar field, a list
# field and a table field. Kept small and literal so an expected offset can be counted
# by eye when a test fails.
VALUES: dict[str, object] = {
    "complaints_text": "Головная боль в затылочной области, тошнота.",
    "icd10_code": "I10",
    "allergies": [
        "Пенициллин — крапивница",
        "Пыльца берёзы — ринит",
    ],
    "medications_list": [
        {"drug": "Периндоприл", "dose": "5 мг", "duration": "длительно"},
        {"drug": "Индапамид", "dose": "", "duration": "3 месяца"},
    ],
}


# --- resolve_path: the three legal addressing modes ---------------------------


def test_resolves_a_scalar_field() -> None:
    assert resolve_path(VALUES, "complaints_text") == VALUES["complaints_text"]


def test_resolves_a_list_item_by_index() -> None:
    assert resolve_path(VALUES, "allergies[0]") == "Пенициллин — крапивница"
    assert resolve_path(VALUES, "allergies[1]") == "Пыльца берёзы — ринит"


def test_resolves_a_table_cell_by_row_and_column() -> None:
    assert resolve_path(VALUES, "medications_list[0].drug") == "Периндоприл"
    assert resolve_path(VALUES, "medications_list[1].duration") == "3 месяца"


def test_resolves_an_empty_cell_to_the_empty_string_not_to_none() -> None:
    """An empty cell exists and is empty; a missing cell does not exist. Collapsing the
    two would make "не указана дозировка" indistinguishable from "нет такой колонки"."""
    assert resolve_path(VALUES, "medications_list[1].dose") == ""


# --- resolve_path: addressable but absent -------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "no_such_field",
        "allergies[9]",
        "medications_list[9].drug",
        "medications_list[0].no_such_column",
    ],
)
def test_absent_targets_resolve_to_none(path: str) -> None:
    """Well-formed paths that point at nothing yield None rather than raising.

    An anchor can outlive the row it referred to — the user deletes a medication and the
    report has not caught up yet. That is an ordinary, expected state of the world, so
    it is a None and not an exception.
    """
    assert resolve_path(VALUES, path) is None


def test_a_negative_index_does_not_wrap_around() -> None:
    """Python's negative indexing would silently resolve `[-1]` to the last row. An
    anchor is a document coordinate, not a Python slice; `-1` addresses nothing."""
    assert resolve_path(VALUES, "allergies[-1]") is None


# --- resolve_path: malformed syntax -------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "",
        "allergies[",
        "allergies]",
        "allergies[]",
        "allergies[abc]",
        "allergies[0][1]",
        "medications_list[0].",
        "medications_list[0]..drug",
        ".drug",
        "medications_list.drug",
    ],
)
def test_malformed_paths_raise(path: str) -> None:
    """Syntax errors are a bug in the producing engine, not a state of the document, so
    they fail loudly. `medications_list.drug` is in this list on purpose: addressing a
    table column without a row index is meaningless, not merely absent."""
    with pytest.raises(AnchorPathError):
        resolve_path(VALUES, path)


def test_a_malformed_path_names_itself_in_the_error() -> None:
    """A path is data an engine generated; the error has to say which one was wrong or
    the report is unactionable."""
    with pytest.raises(AnchorPathError) as excinfo:
        resolve_path(VALUES, "allergies[abc]")
    assert "allergies[abc]" in str(excinfo.value)


# --- make_anchor: REAL offsets ------------------------------------------------


def test_make_anchor_computes_offsets_that_slice_back_to_the_quote() -> None:
    anchor = make_anchor(VALUES, "complaints_text", "затылочной")
    assert anchor is not None

    text = VALUES["complaints_text"]
    assert isinstance(text, str)
    # The defining invariant of the contract, asserted directly.
    assert text[anchor.start : anchor.end] == anchor.quote == "затылочной"


def test_make_anchor_measures_in_characters_not_bytes() -> None:
    """Cyrillic is two bytes per character in UTF-8. An implementation that measured
    bytes would put `start` at roughly twice the correct value and every highlight in
    the app would land in the wrong place — so this is asserted against a known count
    rather than recomputed with the same `str.find` the implementation uses."""
    anchor = make_anchor(VALUES, "complaints_text", "Головная")
    assert anchor is not None
    assert (anchor.start, anchor.end) == (0, 8)


def test_make_anchor_takes_the_first_occurrence() -> None:
    values = {"note": "боль, сильная боль"}
    anchor = make_anchor(values, "note", "боль")
    assert anchor is not None
    assert (anchor.start, anchor.end) == (0, 4)


def test_make_anchor_works_through_a_nested_path() -> None:
    anchor = make_anchor(VALUES, "medications_list[0].duration", "длительно")
    assert anchor is not None
    assert anchor.field_id == "medications_list[0].duration"
    assert (anchor.start, anchor.end) == (0, 9)


def test_make_anchor_returns_none_when_the_quote_is_absent() -> None:
    """An engine that cannot find its own quote must produce a defect with `anchor:
    null`, not an anchor pointing at offset 0."""
    assert make_anchor(VALUES, "complaints_text", "одышка") is None


def test_make_anchor_returns_none_for_an_unresolvable_path() -> None:
    assert make_anchor(VALUES, "no_such_field", "что угодно") is None


def test_make_anchor_produces_a_verifiable_anchor() -> None:
    """`make_anchor` and `verify_anchor` are two halves of one contract; anything the
    former builds the latter must accept."""
    anchor = make_anchor(VALUES, "allergies[0]", "крапивница")
    assert anchor is not None
    assert verify_anchor(VALUES, anchor) is True


# --- verify_anchor: detecting drift -------------------------------------------


def test_verify_accepts_an_anchor_whose_offsets_still_hold() -> None:
    anchor = Anchor(field_id="icd10_code", start=0, end=3, quote="I10")
    assert verify_anchor(VALUES, anchor) is True


def test_verify_fails_after_text_is_inserted_above_the_anchor() -> None:
    """The central failure mode. The user types a sentence at the start of the field;
    every offset below it is now wrong by that many characters, while the quote is
    still perfectly findable."""
    anchor = make_anchor(VALUES, "complaints_text", "затылочной")
    assert anchor is not None

    shifted = dict(VALUES)
    shifted["complaints_text"] = "Впервые обратилась. " + str(VALUES["complaints_text"])

    assert verify_anchor(shifted, anchor) is False
    # ...but the quote survives, which is exactly what the UI's fallback search uses.
    assert anchor.quote in str(shifted["complaints_text"])


def test_verify_fails_when_the_quoted_text_is_gone() -> None:
    edited = dict(VALUES)
    edited["complaints_text"] = "Жалоб не предъявляет."
    anchor = Anchor(field_id="complaints_text", start=0, end=8, quote="Головная")
    assert verify_anchor(edited, anchor) is False


def test_verify_fails_when_the_field_no_longer_exists() -> None:
    anchor = Anchor(field_id="complaints_text", start=0, end=8, quote="Головная")
    assert verify_anchor({}, anchor) is False


def test_verify_fails_when_the_addressed_row_was_deleted() -> None:
    anchor = make_anchor(VALUES, "medications_list[1].drug", "Индапамид")
    assert anchor is not None

    shortened = dict(VALUES)
    shortened["medications_list"] = [VALUES["medications_list"][0]]  # type: ignore[index]

    assert verify_anchor(shortened, anchor) is False


def test_verify_fails_for_out_of_range_offsets_instead_of_raising() -> None:
    """Python slicing clamps out-of-range indices silently, so a naive implementation
    would compare `""` to `""` and report success for a nonsense anchor."""
    anchor = Anchor(field_id="icd10_code", start=90, end=99, quote="")
    assert verify_anchor(VALUES, anchor) is False


def test_verify_fails_for_an_inverted_range() -> None:
    anchor = Anchor(field_id="icd10_code", start=3, end=0, quote="")
    assert verify_anchor(VALUES, anchor) is False


def test_verify_does_not_raise_on_a_malformed_path() -> None:
    """Verification is called while rendering. A malformed path there is a "cannot
    verify", not a crash that takes the whole report down with it."""
    anchor = Anchor(field_id="allergies[", start=0, end=1, quote="П")
    assert verify_anchor(VALUES, anchor) is False


# --- Round trip against the shipped fixture -----------------------------------


def test_the_committed_report_fixture_anchors_verify_against_its_protocol() -> None:
    """The two fixtures under `data/fixtures/` are the published examples of the
    contract. If an anchor in the example report does not actually point at the quoted
    text in the example protocol, the documentation is wrong — and the fixtures are what
    the frontend and the AI team code against.

    The heavy tier is stale in that fixture by design, so only anchors from the fresh
    light tier are required to verify.
    """
    from tests import FIXTURES_DIR, load_json

    values = load_json(FIXTURES_DIR / "protocol.example.json")["values"]
    report = load_json(FIXTURES_DIR / "report.example.json")

    checked = 0
    for raw in report["defects"]:
        if raw["anchor"] is None or raw["tier"] != "light":
            continue
        assert verify_anchor(values, Anchor.from_dict(raw["anchor"])) is True, raw["id"]
        checked += 1

    assert checked > 0, "фикстура отчёта должна содержать хотя бы один якорь light-уровня"
