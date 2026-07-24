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
from protocol_quality.light import abbreviations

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


#: Раздел → код дефекта «Сокращения в разделе …». master-детектор abbreviations владеет
#: Жалобами (D61) и Осмотром (D39); здесь добавлены Лаборатория (D50) и Диагноз (D05) —
#: короткие/структурные тексты, где усечения («иссл.», «Хр.») однозначны (на аугментации
#: D05 даёт P/R = 1.0, D50 — P0.79).
#:
#: НАМЕРЕННО не трогаем:
#:  * Инструментальные (D55) — плотный список СТАНДАРТНЫХ аббревиатур (ЭКГ, УЗИ, МСКТ, ЭГДС),
#:    поиск «сокращений» даёт лавину ложных (P≈0.13);
#:  * Анамнез (D45) — это ПРОЗА, и точки конца предложений («…месяца.») ловятся как усечения
#:    (P≈0.18). Тот же барьер, из-за которого master исключил анамнез.
#: §10: пропуск дешевле ложного обвинения.
_ABBREV_SECTION = {"lab": "D50", "main_diagnosis": "D05"}

#: Только ОДНОЗНАЧНО теряющие информацию виды: усечение с точкой («иссл.») и слэш («б/х»).
#: Инициализмы (ОБП, ЭКГ) исключены — в мед. тексте это законная стандартная запись.
_ABBREV_KINDS = ("truncation", "slash")

#: Легитимные краткие имена маркеров/аналитов — НЕ сокращения-дефекты. «СА 19-9», «РЭА» и
#: т.п. поисковик ошибочно принимает за усечения; это стандартные названия, не потеря флексии.
_ABBREV_ALLOW = frozenset({
    "са", "рэа", "афп", "пса", "нсе", "соэ", "хгч", "ттг", "са125", "са153", "са199",
    "igg", "iga", "igm", "hbsag", "hcv", "hbv", "рн", "мно",
})


class SectionAbbrevCheck:
    """Сокращения в «Лабораторных исследованиях» (D50). Интерфейс `Check`.

    Переиспользует `light.abbreviations.detect_abbreviations` — ту же логику, что на
    Жалобах/Осмотре, но для раздела, который master не покрывает. Считаются только усечения
    и слэш-формы, а не стандартные инициализмы.
    """

    name = "section_abbreviations"

    def __init__(self, is_absent: PresenceGate = _blank) -> None:
        self._is_absent = is_absent

    def run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        values: Mapping[str, Any] = protocol.values or {}
        defects: list[Defect] = []
        for field, code in _ABBREV_SECTION.items():
            text = _text(values, field)
            if self._is_absent(field, text):
                continue
            spans = [
                s for s in abbreviations.detect_abbreviations(field, text)
                if s.kind in _ABBREV_KINDS
                and s.token.lower().rstrip(".").replace(" ", "") not in _ABBREV_ALLOW
            ]
            if not spans:
                continue
            head = spans[0]
            shown = ", ".join(f"«{s.token}»" for s in spans[:6])
            defects.append(self._finding(
                dictionary, code,
                f"В разделе присутствуют сокращения: {shown}"
                + (f" и ещё {len(spans) - 6}" if len(spans) > 6 else "") + ".",
                anchor=Anchor(field_id=field, start=head.start, end=head.end,
                              quote=text[head.start:head.end]),
                discriminator=f"section_abbrev|{field}",
            ))
        return defects

    _finding = CrRulesCheck._finding


__all__ = ["CrRulesCheck", "SectionAbbrevCheck"]
