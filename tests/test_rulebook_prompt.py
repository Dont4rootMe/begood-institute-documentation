"""Сборка промпта из рулбука и схема с уверенностью."""
from __future__ import annotations

from protocol_quality.heavy.llm_engine import _rulebook_prompt, _schema_conf
from protocol_quality.heavy.rulebook import RuleEntry


def test_prompt_lists_code_with_its_nl_rule():
    entries = [RuleEntry("D24", "medications", "у ЧАСТИ препаратов не указана доза (мг/мл/г)", False)]
    p = _rulebook_prompt("Лекарственные средства", "Париет 1 раз в день", {}, entries, "medications")
    assert "D24" in p and "не указана доза" in p


def test_prompt_marks_judgment_entries():
    entries = [RuleEntry("D02", "main_diagnosis", "диагноз не обоснован данными", True)]
    p = _rulebook_prompt("Основной диагноз", "Гастрит", {"Жалобы": "боль"}, entries, "main_diagnosis")
    assert "D02" in p and "подозрен" in p.lower()


def test_schema_requires_confidence():
    s = _schema_conf(["D24"])
    item = s["properties"]["нарушения"]["items"]
    assert "уверенность" in item["properties"] and "уверенность" in item["required"]
    assert item["properties"]["код"]["enum"] == ["D24"]
