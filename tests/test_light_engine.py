"""Light-tier behaviour that the scoring and dictionary suites cannot see.

These assert engine POLICY, not engine heuristics: nothing here pins a threshold or a
specific code count, because the stub checks are placeholders the AI team will replace.
What is pinned is the contract a replacement must keep honouring.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from protocol_quality.contracts import Dictionary, ProtocolDoc
from protocol_quality.dictionary import load_dictionary
from protocol_quality.light.checks import protocol_is_unwritten
from protocol_quality.light.engine import StubLightEngine
from protocol_quality.scoring import score

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dictionary() -> Dictionary:
    return load_dictionary(REPO_ROOT / "data" / "dictionary.json")


@pytest.fixture(scope="module")
def filled_values() -> dict[str, Any]:
    fixture = json.loads(
        (REPO_ROOT / "data" / "fixtures" / "protocol.example.json").read_text("utf-8")
    )
    return fixture["values"]


@pytest.fixture
def blank_values(filled_values: dict[str, Any]) -> dict[str, Any]:
    """Every field of the real schema, emptied — an untouched «создать с нуля» draft."""
    return {
        key: ("" if isinstance(value, str) else ([] if isinstance(value, list) else value))
        for key, value in filled_values.items()
    }


def analyze(values: dict[str, Any], dictionary: Dictionary):
    doc = ProtocolDoc(
        id="t",
        title="t",
        created_at="2026-07-21T00:00:00Z",
        updated_at="2026-07-21T00:00:00Z",
        values=values,
    )
    return StubLightEngine().analyze(doc, dictionary)


def test_an_unwritten_protocol_earns_no_criterion_a_norm(
    blank_values: dict[str, Any], dictionary: Dictionary
) -> None:
    """The regression guard for a demo-visible embarrassment.

    Medications, lab and instrumental are graded by walking the rows a table already
    has, so an EMPTY table produced no findings and those criteria kept full marks. A
    blank protocol scored 53/100 with «Лекарственные средства» — the heaviest criterion
    at 35 points — rendered green. A document nobody wrote must not be rated as correct.
    """
    criteria, total = score(analyze(blank_values, dictionary), dictionary)

    assert [c.id for c in criteria if c.status == "norm"] == []
    assert all(c.earned < c.weight for c in criteria)
    assert total.band == "poor"


def test_a_filled_protocol_is_not_treated_as_unwritten(
    filled_values: dict[str, Any], dictionary: Dictionary
) -> None:
    """The other half of the guard: the blank-protocol rule must stay narrow enough that
    it never fires on a real document."""
    assert protocol_is_unwritten(filled_values) is False

    codes = {d.code for d in analyze(filled_values, dictionary)}
    assert "MED-004" not in codes
    assert "LAB-001" not in codes
    assert "INS-001" not in codes


def test_an_empty_section_alone_does_not_trigger_the_unwritten_rule(
    filled_values: dict[str, Any], dictionary: Dictionary
) -> None:
    """A protocol whose medications table is legitimately empty is judged on its merits
    (by MED-004 against an established diagnosis), not condemned as unwritten."""
    values = dict(filled_values)
    values["medications_list"] = []

    assert protocol_is_unwritten(values) is False


def test_findings_are_stable_across_identical_runs(
    filled_values: dict[str, Any], dictionary: Dictionary
) -> None:
    """Ids are content-derived, not counter-derived. Re-analysing an unchanged protocol
    must produce identical ids, or every debounced keystroke re-keys the React list and
    the sidebar flickers."""
    first = [(d.id, d.code) for d in analyze(filled_values, dictionary)]
    second = [(d.id, d.code) for d in analyze(filled_values, dictionary)]

    assert first == second


def test_every_emitted_code_exists_in_the_closed_dictionary(
    filled_values: dict[str, Any], blank_values: dict[str, Any], dictionary: Dictionary
) -> None:
    """The vocabulary is closed. An engine may not invent a code."""
    known = {d.code for d in dictionary.defects}

    for values in (filled_values, blank_values):
        for defect in analyze(values, dictionary):
            assert defect.code in known
            definition = next(d for d in dictionary.defects if d.code == defect.code)
            # Severity and criterion come from the dictionary, never from the check.
            assert defect.severity == definition.severity
            assert defect.criterion_id == definition.criterion_id
