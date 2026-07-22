"""Реестр проверок лёгкого уровня.

Этот модуль НИЧЕГО НЕ ДЕТЕКТИРУЕТ. Он только перечисляет детекторы в порядке вызова и
даёт им общий интерфейс. Вся логика живёт в соседних модулях, каждый из которых
портирован из `research/` вместе со своими замерами.

## Порядок и шлюз

`presence` идёт ПЕРВЫМ, и это не стиль, а инвариант эталонной разметки: когда раздел
пуст, заказчик ставит РОВНО ОДИН дефект — presence — и никогда второго. 319 случаев из
319, без исключений. Поэтому все остальные детекторы обязаны молчать на пустом разделе,
и каждому из них шлюз ПЕРЕДАЁТСЯ ЯВНО (`is_absent=...`), а не импортируется внутри.
Так решение «пуст ли раздел» имеет одного владельца: подмените presence — и поменяется
поведение всех, а не только его собственное.

## Что закрыто и чем

| детектор       | дефектов | F1 на train | честная оценка |
|----------------|---------:|------------:|----------------|
| presence       |      319 |       1.000 | 0.971 на 30 примерах после факта |
| medications    |      173 |       1.000 | 0.957 на 24 примерах после факта |
| completeness   |      248 |       0.803 | не мерена вне корпуса |
| diagnosis      |       68 |       0.993 | не мерена вне корпуса |
| abbreviations  |      129 |       1.000 | **0.475** на бенчмарке из 546 примеров |

Числа на train завышены по построению: детекторы писались, глядя на эти данные, а корпус
вырожден (600 из 609 протоколов — синтетика из шаблонов, один текст осмотра встречается
123 раза). Единственные честные цифры — в правом столбце.

## Про abbreviations

Нынешняя реализация закрывает ОДИН вид сокращений из восьми: усечения с точкой
(«удовл.»), и не видит ни `ЭГДС`, ни `б/б`, ни `хар-ра`, ни `H. pylori`. На независимом
бенчмарке это даёт recall 0.312 при точности 0.997. Замена строится отдельно; она
подключается подменой ОДНОЙ строки в `CHECK_REGISTRY` ниже, потому что интерфейс
детектора от реализации отвязан.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

from protocol_quality.contracts import Defect, Dictionary, ProtocolDoc
from protocol_quality.light import (
    abbreviations,
    completeness,
    diagnosis,
    medications,
    presence,
)

#: Тир, который проставляется каждому дефекту этого уровня.
TIER = "light"


@runtime_checkable
class Check(Protocol):
    """Одна проверка лёгкого уровня. Детерминированная, без побочных эффектов, быстрая."""

    name: str

    def run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        """Все находки этой проверки. «Ничего не нашёл» — это `[]`, не исключение."""
        ...


def _section_is_absent(criterion: str, text: str) -> bool:
    """Общий шлюз пустоты: единственный владелец решения «раздел не заполнен».

    Передаётся каждому детектору явно, чтобы подмена presence меняла поведение всей
    цепочки разом. Внутри — портированный `presence.detect_absence`, а не `str.strip()`:
    он распознаёт и «терапия не назначена», и «см. выписку», и невидимые символы
    U+200B / U+FEFF, которых `.strip()` не снимает.

    `criterion` принимается и как id, и как русское название — `detect_absence`
    приводит их к одному виду сам.
    """
    return presence.detect_absence(criterion, text).absent


def _bound_gate(criterion: str):
    """Тот же шлюз, но с уже подставленным критерием.

    Нужен потому, что детектор терапии работает ровно с одним разделом и объявляет свой
    шлюз как `(text) -> bool`, а остальные — как `(criterion, text) -> bool`. Разница
    сигнатур осмысленна, и сводить её лучше здесь, чем ломать чей-то интерфейс.
    """

    def gate(text: str) -> bool:
        return _section_is_absent(criterion, text)

    return gate


class PresenceCheck:
    """Пустые разделы — по одному дефекту на каждый, и ничего сверх того."""

    name = "presence"

    def run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        return presence.check(protocol, dictionary)


class MedicationsCheck:
    """Класс A по терапии: доза, кратность, курс, МНН, дублирование, гомеопатия."""

    name = "medications"

    def run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        return medications.MedicationsCheck(
            is_absent=_bound_gate(medications.CRITERION_ID)
        ).run(protocol.values or {}, dictionary)


class CompletenessCheck:
    """Неинформативность и частичность разделов — пункт 4.2 MVP."""

    name = "completeness"

    def run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        return completeness.detect(protocol, dictionary, is_absent=_section_is_absent)


class DiagnosisCheck:
    """Форма основного диагноза: «под вопросом» и кодировка МКБ-10."""

    name = "diagnosis"

    def run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        return diagnosis.detect(protocol, dictionary, is_absent=_section_is_absent)


class AbbreviationsCheck:
    """Сокращения в Жалобах и Осмотре.

    Слабое звено набора: на независимом бенчмарке F1 0.475 против 1.000 на вырожденном
    корпусе заказчика. Заменяется подменой этой строки в реестре.
    """

    name = "abbreviations"

    def run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        return abbreviations.detect(protocol, dictionary, is_absent=_section_is_absent)


#: Порядок значим ТОЛЬКО в одном месте: presence обязан идти первым, потому что все
#: остальные спрашивают его шлюз. Между собой прочие независимы и не пересекаются по
#: критериям, кроме diagnosis и completeness — оба трогают «Основной диагноз», но разные
#: формулировки, и конфликта не возникает.
CHECK_REGISTRY: tuple[Check, ...] = (
    PresenceCheck(),
    MedicationsCheck(),
    CompletenessCheck(),
    DiagnosisCheck(),
    AbbreviationsCheck(),
)


__all__ = [
    "CHECK_REGISTRY",
    "TIER",
    "AbbreviationsCheck",
    "Check",
    "CompletenessCheck",
    "DiagnosisCheck",
    "MedicationsCheck",
    "PresenceCheck",
]
