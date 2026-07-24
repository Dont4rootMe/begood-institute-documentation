"""LlmHeavyRulebookEngine на поддельном клиенте — без Ollama.

Проверяем: закрытость словаря, порог уверенности (обычный и судительный), инвариант
«обоснование не должно отрицать нарушение», дедуп по коду.
"""
from __future__ import annotations

from pathlib import Path

from protocol_quality.contracts import ProtocolDoc
from protocol_quality.dictionary import load_dictionary
from protocol_quality.heavy.llm_engine import LlmHeavyRulebookEngine

DICT = load_dictionary(Path("data/dictionary.json"))


class FakeClient:
    """Возвращает заготовленный ответ, если ключ встречается в промпте критерия."""

    def __init__(self, by_prompt):
        self.by_prompt = by_prompt

    def json(self, prompt, schema, **kw):
        for key, payload in self.by_prompt.items():
            if key in prompt:
                return payload, 1.0
        return {"нарушения": []}, 1.0


def _doc(**over):
    values = {
        "medications": "Париет 1 раз в день", "main_diagnosis": "Гастрит",
        "icd10": "K29.3", "age": "41", "complaints": "На боль",
    }
    values.update(over)
    return ProtocolDoc(id="t", title="t", created_at="x", updated_at="x", values=values)


def test_high_confidence_defect_kept():
    fake = FakeClient({"Лекарственные средства": {"нарушения": [
        {"код": "D24", "цитата": "Париет 1 раз в день", "обоснование": "доза не указана",
         "уверенность": 0.9}]}})
    codes = [d.code for d in LlmHeavyRulebookEngine().analyze_with_client(_doc(), DICT, fake)]
    assert "D24" in codes


def test_low_confidence_dropped():
    fake = FakeClient({"Лекарственные средства": {"нарушения": [
        {"код": "D24", "цитата": "", "обоснование": "доза не указана", "уверенность": 0.2}]}})
    codes = [d.code for d in LlmHeavyRulebookEngine().analyze_with_client(_doc(), DICT, fake)]
    assert "D24" not in codes


def test_judgment_code_needs_higher_confidence():
    # D02 — судительный: 0.6 ниже judgment_threshold (0.7) → отбрасывается.
    fake = FakeClient({"Основной диагноз": {"нарушения": [
        {"код": "D02", "цитата": "Гастрит", "обоснование": "диагноз не обоснован",
         "уверенность": 0.6}]}})
    codes = [d.code for d in LlmHeavyRulebookEngine().analyze_with_client(_doc(), DICT, fake)]
    assert "D02" not in codes


def test_unknown_code_dropped():
    fake = FakeClient({"Лекарственные средства": {"нарушения": [
        {"код": "D999", "цитата": "x", "обоснование": "y", "уверенность": 0.9}]}})
    assert LlmHeavyRulebookEngine().analyze_with_client(_doc(), DICT, fake) == []


def test_reason_denying_violation_dropped():
    fake = FakeClient({"Лекарственные средства": {"нарушения": [
        {"код": "D24", "цитата": "Париет 20 мг", "обоснование": "доза указана",
         "уверенность": 0.9}]}})
    codes = [d.code for d in LlmHeavyRulebookEngine().analyze_with_client(_doc(), DICT, fake)]
    assert "D24" not in codes


def test_empty_section_not_sent_to_llm():
    # Пустой раздел лекарств: presence владеет им, LLM не зовётся → нет находок по нему.
    fake = FakeClient({"Лекарственные средства": {"нарушения": [
        {"код": "D24", "цитата": "", "обоснование": "доза не указана", "уверенность": 0.9}]}})
    codes = [d.code for d in LlmHeavyRulebookEngine().analyze_with_client(_doc(medications=""), DICT, fake)]
    assert "D24" not in codes
