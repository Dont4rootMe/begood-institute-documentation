"""Структурные инварианты рулбука: покрытие словаря, непересечение с light-core."""
from __future__ import annotations

from pathlib import Path

from protocol_quality.dictionary import load_dictionary
from protocol_quality.heavy.rulebook import (
    RULEBOOK,
    RuleEntry,
    rulebook_codes,
    validate_rulebook,
)
from protocol_quality.rag.engines import LIGHT_CORE_CODES

DICT = load_dictionary(Path("data/dictionary.json"))


def test_every_entry_code_is_in_dictionary():
    known = {d.code for d in DICT.defects}
    assert rulebook_codes() <= known


def test_rulebook_excludes_light_owned():
    overlap = rulebook_codes() & LIGHT_CORE_CODES
    assert overlap == set(), f"рулбук перекрывает коды light-core: {overlap}"


def test_rulebook_covers_all_non_light_codes():
    known = {d.code for d in DICT.defects}
    target = known - LIGHT_CORE_CODES
    missing = target - rulebook_codes()
    assert missing == set(), f"коды без правила: {sorted(missing)}"


def test_rulebook_criterion_ids_match_dictionary():
    validate_rulebook(DICT, LIGHT_CORE_CODES)  # не должно бросать


def test_entries_have_nonempty_nl():
    for entries in RULEBOOK.values():
        for e in entries:
            assert isinstance(e, RuleEntry) and e.nl.strip(), f"пустой критерий у {e.code}"
