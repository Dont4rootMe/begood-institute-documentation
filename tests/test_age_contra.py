"""Детский D18 (возрастное противопоказание), вынесенный из standard_rules.

Проверяет ровно карвинг: только возрастная ветвь D18, без онкомаркеров/непрофильных
исследований (D52/D54/D57), которые остались в standard_rules как синтетика-память.
"""
from __future__ import annotations

from pathlib import Path

from protocol_quality.contracts import ProtocolDoc
from protocol_quality.dictionary import load_dictionary
from protocol_quality.light.age_contra import AgeContraindicationCheck

DICT = load_dictionary(Path("data/dictionary.json"))


def _doc(age: str, meds: str) -> ProtocolDoc:
    return ProtocolDoc(
        id="t", title="t", created_at="x", updated_at="x",
        values={
            "age": age, "medications": meds,
            "main_diagnosis": "Гастрит", "icd10": "K29.3",
        },
    )


def test_child_amoxicillin_flags_d18():
    doc = _doc("4", "Амоксициллин 500 мг 2 раза в день 7 дней")
    codes = [d.code for d in AgeContraindicationCheck().run(doc, DICT)]
    assert codes == ["D18"]


def test_adult_amoxicillin_no_flag():
    doc = _doc("41", "Амоксициллин 500 мг 2 раза в день 7 дней")
    assert AgeContraindicationCheck().run(doc, DICT) == []


def test_no_age_no_flag():
    doc = _doc("", "Амоксициллин 500 мг 2 раза в день 7 дней")
    assert AgeContraindicationCheck().run(doc, DICT) == []


def test_child_but_drug_allowed_at_age_no_flag():
    # Кларитромицин разрешён с 3 лет; ребёнку 5 — не противопоказан.
    doc = _doc("5", "Кларитромицин 250 мг 2 раза в день 7 дней")
    assert AgeContraindicationCheck().run(doc, DICT) == []


def test_empty_meds_no_flag():
    doc = _doc("4", "")
    assert AgeContraindicationCheck().run(doc, DICT) == []
