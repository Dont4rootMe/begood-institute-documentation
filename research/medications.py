"""Критерий «Лекарственные средства» — единая точка входа.

    detect_medication_defects(text) -> list[Finding]

Собирает три детектора в один конвейер и отвечает за то, за что не отвечает ни один из
них по отдельности: за НЕПРОТИВОРЕЧИВОСТЬ выданного набора и за порядок.

КОНВЕЙЕР
    presence-шлюз → кванторы (med01) → номенклатура (med02) → дублирование (med03)

ШЛЮЗ — не оптимизация, а инвариант разметки. Если раздел пуст, эталон ставит РОВНО ОДИН
дефект («Не назначена терапия.») и никаких других. Проверено на train: среди 56
протоколов с пустым разделом нет ни одного, где эталон добавил бы к нему что-то ещё.
Поэтому шлюз возвращает этот один дефект и обрывает конвейер, а не «фильтрует» остальные.

ЧТО ЭТОТ МОДУЛЬ ДОБАВЛЯЕТ СВЕРХ СУММЫ ТРЁХ

1. РАЗБОР ПОЛЯ ОДИН РАЗ. Каждый из трёх модулей в одиночку зовёт `parse_prescriptions`
   сам; здесь поле парсится однократно и записи передаются детекторам готовыми. Экономия
   ~2/3 бюджета — разбор дороже всех правил вместе взятых.

2. ПРОВЕРКА КОНФЛИКТОВ (`_assert_consistent`). Два квантора длительности взаимно
   исключают друг друга; выдать их вместе — заведомая ошибка, которую F1 покажет как
   один FP, а эксперту она стоит доверия ко всему отчёту. Проверка — ассерт, а не
   тихая фильтрация: если она сработает, это баг детектора, и его надо чинить, а не
   заметать.

3. ДЕДУПЛИКАЦИЯ ФОРМУЛИРОВОК. Эталонные дефекты — МНОЖЕСТВО строк. Одна и та же
   формулировка в списке дважды — гарантированный FP.

ЧЕГО ЭТОТ МОДУЛЬ НЕ ДЕЛАЕТ
    Не переоценивает решения детекторов и не «сглаживает» их. Если med01 обвиняет там,
    где кратность выражена словами («1 кап утром 1 кап наночь», reference №4), здесь это
    обвинение пройдёт насквозь. Чинить надо в med01.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import med01_quantifiers as quantifiers
import med02_nomenclature as nomenclature
import med03_duplication as duplication
from corpus import PRESENCE_DEFECT, WEIGHTS
from meds import (
    DEFECT_DURATION_NONE,
    DEFECT_DURATION_PARTIAL,
    SEVERITY,
    DrugEntry,
    parse_prescriptions,
)
from presence import detect_absence

CRITERION = "Лекарственные средства"
WEIGHT = WEIGHTS[CRITERION]

#: Дефект пустого раздела. Красный, списывает все 35 баллов.
DEFECT_ABSENT = PRESENCE_DEFECT[CRITERION]

#: Тяжесть всех восьми строк, которые может выдать критерий (семь класса A + пустота).
ALL_SEVERITY: dict[str, str] = {**SEVERITY, DEFECT_ABSENT: "красный"}

#: Пары формулировок, которые НЕ МОГУТ стоять в одном протоколе одновременно.
#: Кванторы «ни для одного» и «не для всех» — логические антонимы: множество записей без
#: слота либо совпадает со всеми записями, либо нет. Третьего не дано.
MUTUALLY_EXCLUSIVE: tuple[tuple[str, str], ...] = (
    (DEFECT_DURATION_NONE, DEFECT_DURATION_PARTIAL),
    (quantifiers.DEFECT_DOSE_ALL, quantifiers.DEFECT_DOSE),
    (quantifiers.DEFECT_FREQUENCY_ALL, quantifiers.DEFECT_FREQUENCY),
)


@dataclass(frozen=True)
class Finding:
    """Один дефект критерия, готовый к выдаче.

    formulation — ДОСЛОВНАЯ строка эталона, посимвольно.
    span        — (start, end) в ИСХОДНОМ тексте поля для подсветки; None только у
                  дефекта пустоты, которому нечего подсвечивать.
    reason      — фраза эксперту: почему движок так решил.
    severity    — «красный» / «жёлтый», из справочника.
    source      — какой модуль принял решение; нужно при разборе жалоб.
    """

    formulation: str
    span: tuple[int, int] | None
    reason: str
    severity: str
    source: str


def _assert_consistent(findings: list[Finding], text: str) -> None:
    """Инварианты выдачи. Нарушение — баг, а не повод отфильтровать."""
    formulations = [f.formulation for f in findings]

    assert len(formulations) == len(set(formulations)), (
        f"формулировка выдана дважды: {formulations}"
    )

    for left, right in MUTUALLY_EXCLUSIVE:
        assert not (left in formulations and right in formulations), (
            f"взаимоисключающие кванторы вместе: {left!r} + {right!r}"
        )

    if DEFECT_ABSENT in formulations:
        assert len(formulations) == 1, (
            f"шлюз пустоты не сработал как шлюз: {formulations}"
        )

    for finding in findings:
        if finding.span is None:
            continue
        start, end = finding.span
        assert 0 <= start < end <= len(text), (
            f"span вне границ текста: {finding.span} при len={len(text)}"
        )


def detect_medication_defects(text: str) -> list[Finding]:
    """Все дефекты класса A критерия «Лекарственные средства».

    Порядок детерминирован: пустота → кванторы (длительность, доза, кратность) →
    номенклатура (МНН, гомеопатия) → дублирование. Один и тот же вход всегда даёт
    побайтово один и тот же выход — это требование к движку, а не удобство.
    """
    verdict = detect_absence(CRITERION, text)
    if verdict.absent:
        # ШЛЮЗ. Ровно один дефект, конвейер обрывается.
        found = [Finding(DEFECT_ABSENT, None, verdict.reason, "красный", "presence")]
        _assert_consistent(found, text)
        return found

    entries: list[DrugEntry] = parse_prescriptions(text)
    if not entries:
        # Раздел непуст, но ни одного назначения не разобрано. Обвинять не в чем:
        # утверждать «доза не указана» можно только про существующее назначение.
        return []

    found: list[Finding] = []
    for raw, source in (
        *((f, "med01") for f in quantifiers.detect_entries(entries)),
        *((f, "med02") for f in nomenclature.no_inn(entries)),
        *((f, "med02") for f in nomenclature.homeopathy(entries)),
        *((f, "med03") for f in duplication.detect_entries(entries)),
    ):
        found.append(
            Finding(
                formulation=raw.formulation,
                span=raw.span,
                reason=raw.reason,
                severity=ALL_SEVERITY[raw.formulation],
                source=source,
            )
        )

    _assert_consistent(found, text)
    return found


def status(findings: list[Finding]) -> str:
    """Статус критерия из выданных дефектов: красный ≻ жёлтый ≻ зелёный."""
    severities = {f.severity for f in findings}
    if "красный" in severities:
        return "красный"
    return "жёлтый" if severities else "зелёный"


def deduction(criterion_status: str, weight: int) -> int:
    """Списание баллов. Красный — весь вес, жёлтый — ceil(вес/2)."""
    if criterion_status == "красный":
        return weight
    if criterion_status == "жёлтый":
        return math.ceil(weight / 2)
    return 0


if __name__ == "__main__":
    sys.exit(__import__("med_evaluate").main())
