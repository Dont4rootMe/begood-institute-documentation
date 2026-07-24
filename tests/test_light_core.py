"""LightCoreEngine — только переносимые детерминированные правила.

Гарантия: на протоколе, специально сконструированном так, чтобы триггерить намайненные
на синтетику правила (онкомаркеры, препарат без дозы, непрофильное УЗИ), light-core НЕ
выдаёт «синтетических» кодов — они теперь принадлежат рулбуку тяжёлого тира.
"""
from __future__ import annotations

from pathlib import Path

from protocol_quality.contracts import ProtocolDoc
from protocol_quality.dictionary import load_dictionary
from protocol_quality import registry
from protocol_quality.rag.engines import LightCoreEngine, LIGHT_CORE_CODES

DICT = load_dictionary(Path("data/dictionary.json"))

#: Переносимый набор кодов, который light-core вправе выдавать. D18 — общий с рулбуком.
PORTABLE = {
    "D09", "D11", "D34", "D41", "D48", "D53", "D58",  # presence
    "D39", "D61", "D05", "D50",                        # сокращения
    "D03", "D06",                                      # диагноз
    "D18",                                             # детский возраст (общий)
}


def test_light_core_registered():
    assert registry.resolve_engine("light", "light-core").name == "light-core"


def test_light_core_only_emits_portable_codes():
    doc = ProtocolDoc(id="t", title="t", created_at="x", updated_at="x", values={
        "complaints": "На боль", "anamnesis": "Жалобы 3 дня", "examination": "Сост. удовл.",
        "main_diagnosis": "Гастрит?", "icd10": "K29.3",
        "lab": "онкомаркеры СА 19-9, РЭА", "instrumental": "УЗИ щитовидной железы",
        "medications": "Париет 1 раз в день", "age": "41", "sex": "М"})
    codes = {d.code for d in LightCoreEngine().analyze(doc, DICT)}
    assert codes <= PORTABLE, f"light-core утёк непереносимые коды: {codes - PORTABLE}"


def test_light_core_codes_constant_matches_ownership():
    assert LIGHT_CORE_CODES == frozenset({
        "D09", "D11", "D34", "D41", "D48", "D53", "D58",
        "D39", "D61", "D05", "D50", "D03", "D06",
    })  # D18 общий, не исключается из рулбука


def test_light_core_still_catches_empty_and_under_question():
    # Пустой осмотр → presence D34; диагноз под вопросом → D06.
    doc = ProtocolDoc(id="t", title="t", created_at="x", updated_at="x", values={
        "complaints": "На изжогу", "anamnesis": "Болен 2 недели", "examination": "",
        "main_diagnosis": "Хронический гастрит?", "icd10": "K29.5",
        "lab": "ОАК", "instrumental": "ЭГДС", "medications": "Омепразол 20 мг", "age": "40"})
    codes = {d.code for d in LightCoreEngine().analyze(doc, DICT)}
    assert "D34" in codes and "D06" in codes
