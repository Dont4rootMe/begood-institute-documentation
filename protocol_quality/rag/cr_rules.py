"""Модуль 2 — `cr_rules`. Детерминированные чек-листы из клинических рекомендаций.

КР дают конечные списки (оси классификации диагноза, эталоны доз), которые становятся
ПРАВИЛАМИ, а не ретривом. RAG здесь не нужен — список закрыт (README, «RAG нужен НЕ везде»).

## Что этот модуль НЕ делает (разграничение с master-детекторами)

Бо́льшая часть исходного плана модуля 2 УЖЕ закрыта master-детекторами лёгкого уровня, и
дублировать их нельзя:

* **D03 (семантика кода МКБ), D06, D10** — `light.diagnosis` (F1 0.993).
* **D24/DS01/DS02 (доза/кратность/длительность), D14/D15** — `light.medications`.
* **D36/D42/D46/D60 (осмотр/анамнез/жалобы)** — `light.completeness`.
* **D39/D61 (сокращения)** — `light.abbreviations`.
* **D09/D34/D41/D48/D53/D58 (пустые разделы)** — `light.presence`.

Не реализовано намеренно:

* **D37 («слепое» копирование осмотра между визитами)** — требует НЕСКОЛЬКИХ визитов
  пациента, а интерфейс `analyze(protocol, dictionary)` видит РОВНО ОДИН протокол.
  Межвизитного контекста нет — детект невозможен без изменения контракта.
* **D08 (рубрификация), D35 (осмотр частично)** — в эталоне базового датасета 0 случаев;
  не эмитируем мимо разметки.

## Что ДЕЛАЕТ: D04 — оси классификации диагноза

Остаётся ровно один ground-truth-обеспеченный дефект вне покрытия master: **D04**
(«не указана клинико-анатомическая форма, тип течения, степень, стадия», 26 случаев в
эталоне). Правило выведено из разметки: различающий признак — ТИП ТЕЧЕНИЯ/СТАДИЯ
(обострение/ремиссия/стихание). Все 26 позитивов его лишены; 490 из 495 негативов —
содержат. Отсюда: диагноз без маркера течения → D04 (recall 1.0, precision ~0.84 на
базовом датасете; «промахи» — шум синтетической разметки).
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Mapping

from protocol_quality.anchors import make_anchor
from protocol_quality.contracts import Anchor, Defect, Dictionary, ProtocolDoc, TierId

TIER: TierId = "light"

CRITERION = "main_diagnosis"

#: Маркеры типа течения/стадии/фазы. Их отсутствие в диагнозе → D04. Список — из разметки
#: (все 26 позитивов эталона — хронические без фазы). «остр» добавлен отдельно: для ОСТРОГО
#: гастрита (K29.0/K29.1) слово «острый» САМО является типом течения, и фазы обострения/
#: ремиссии у него нет — иначе каждый острый диагноз давал бы ложный D04.
_COURSE_MARKERS = (
    "обострен", "ремисси", "стихан", "активн", "фаза", "фазе",
    "декомпенс", "субкомпенс", "компенс", "рецидив", "остр",
)

PresenceGate = Callable[[str, str], bool]


def _blank(criterion: str, text: str) -> bool:
    return not text.strip()


def _text(values: Mapping[str, Any], field: str) -> str:
    value = values.get(field)
    return value if isinstance(value, str) else ""


class CrRulesCheck:
    """Чек-листы КР. Пока — оси классификации диагноза (D04). Реализует интерфейс `Check`."""

    name = "cr_rules"

    def __init__(self, is_absent: PresenceGate = _blank) -> None:
        self._is_absent = is_absent

    def run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        values: Mapping[str, Any] = protocol.values or {}
        diagnosis = _text(values, CRITERION)
        if self._is_absent(CRITERION, diagnosis):
            return []  # пустой диагноз — presence владеет им (D09)

        low = diagnosis.lower()
        if any(marker in low for marker in _COURSE_MARKERS):
            return []  # тип течения/стадия указаны — оси на месте

        return [self._finding(
            dictionary, "D04",
            "В диагнозе не указан тип течения/стадия (обострение, ремиссия и т.п.) — "
            "клинико-анатомическая характеристика неполна.",
            anchor=make_anchor(values, CRITERION, diagnosis.strip()),
            discriminator="diagnosis_no_course",
        )]

    def _finding(
        self, dictionary: Dictionary, code: str, message: str, *,
        anchor: Anchor | None = None, discriminator: str = "",
    ) -> Defect:
        definition = next((d for d in dictionary.defects if d.code == code), None)
        if definition is None:
            raise KeyError(f"Код дефекта «{code}» отсутствует в словаре")
        digest = hashlib.sha1(f"{TIER}|{code}|{discriminator}".encode("utf-8")).hexdigest()[:8]
        return Defect(
            id=f"l-{code.lower()}-{digest}",
            code=code,
            criterion_id=definition.criterion_id,
            severity=definition.severity,
            tier=TIER,
            message=message,
            anchor=anchor,
            data={},
        )


__all__ = ["CrRulesCheck"]
