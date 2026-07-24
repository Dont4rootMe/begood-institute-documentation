"""Возрастное противопоказание препарата (детский D18) — переносимое правило.

Вынесено из `rag/standard_rules.py`: там D18-возраст жил вместе с намайненными на
синтетику онкомаркер-триггером (D52) и списком непрофильных исследований (D54/D57).
Возрастные пороги — реальные клинические константы (КР837/инструкции), они переносятся
на реальные данные; остальное из standard_rules — нет. Поэтому в `light-core` берётся
ТОЛЬКО эта ветвь.

Взрослые противопоказания (по диагнозу/беременности) — суждение, они уходят в rulebook
тяжёлого тира. Один код D18 у двух владельцев не создаёт дубля: связка тиров дедуплицирует
дефекты по коду.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping

from protocol_quality.anchors import make_anchor
from protocol_quality.contracts import Anchor, Defect, Dictionary, ProtocolDoc, TierId
from protocol_quality.light import meds_vocab

TIER: TierId = "light"
CRITERION = "medications"

#: Минимальный возраст (лет) для препарата/группы — детский D18. Из КР837/инструкций.
#: Копия из standard_rules: один и тот же клинический факт, оставлен переносимым.
_AGE_MIN_BY_INN: dict[str, int] = {
    "амоксициллин": 5,
    "метронидазол": 6,
    "тетрациклин": 8,
    "кларитромицин": 3,
    "джозамицин": 3,
    "омепразол": 12,
    "пантопразол": 12,
    "эзомепразол": 12,
    "рабепразол": 12,
    "лансопразол": 12,
    "висмута трикалия дицитрат": 4,
    "висмут": 4,
}


def _is_child(age_text: str) -> tuple[bool, int | None]:
    """Ребёнок ли пациент и его возраст в годах.

    «10 мес» без «лет»/«год» — младенец (0 лет для порогов). Возраст неизвестен → не
    ребёнок (не выдумываем педиатрический контекст).
    """
    low = age_text.lower()
    match = re.search(r"\d+", low)
    if not match:
        return (False, None)
    number = int(match.group())
    if ("мес" in low or "месяц" in low) and "лет" not in low and "год" not in low:
        return (True, 0)
    return (number < 18, number)


def _age_threshold(inn: str) -> int | None:
    """Порог возраста для МНН, в т.ч. по подстроке (висмута трикалия дицитрат → висмут)."""
    if inn in _AGE_MIN_BY_INN:
        return _AGE_MIN_BY_INN[inn]
    for stem, threshold in _AGE_MIN_BY_INN.items():
        if stem in inn:
            return threshold
    return None


def _quote_at(text: str, needle: str) -> str:
    i = text.lower().find(needle.lower())
    return text[i : i + len(needle)] if i >= 0 else needle


def _text(values: Mapping[str, Any], field: str) -> str:
    value = values.get(field)
    return value if isinstance(value, str) else ""


def _finding(dictionary: Dictionary, message: str, anchor: Anchor | None,
             discriminator: str) -> Defect:
    definition = next((d for d in dictionary.defects if d.code == "D18"), None)
    if definition is None:
        raise KeyError("Код дефекта «D18» отсутствует в словаре")
    digest = hashlib.sha1(f"{TIER}|D18|{discriminator}".encode("utf-8")).hexdigest()[:8]
    return Defect(
        id=f"l-d18-{digest}",
        code="D18",
        criterion_id=definition.criterion_id,
        severity=definition.severity,
        tier=TIER,
        message=message,
        anchor=anchor,
        data={},
    )


class AgeContraindicationCheck:
    """Детский D18: препарат назначен ребёнку младше разрешённого для него возраста.

    Реализует интерфейс `Check` лёгкого уровня: `run(protocol, dictionary) -> list[Defect]`.
    """

    name = "age_contra"

    def run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        values: Mapping[str, Any] = protocol.values or {}
        meds = _text(values, CRITERION)
        if not meds.strip():
            return []  # пустой раздел — presence владеет им (D11)
        is_child, age = _is_child(_text(values, "age"))
        if not is_child or age is None:
            return []

        defects: list[Defect] = []
        for entry in meds_vocab.parse_prescriptions(meds):
            key = entry.key
            if not key:
                continue
            threshold = _age_threshold(key)
            if threshold is not None and age < threshold:
                name = entry.inn or entry.brand or key
                anchor = make_anchor(values, CRITERION, _quote_at(meds, name))
                defects.append(_finding(
                    dictionary,
                    f"Препарат «{name}» противопоказан в возрасте {age} лет "
                    f"(разрешён с {threshold} лет).",
                    anchor,
                    discriminator=f"pediatric_contraindication|{key}|{age}",
                ))
        return defects


__all__ = ["AgeContraindicationCheck", "CRITERION", "TIER"]
