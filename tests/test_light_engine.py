"""Свойства лёгкого уровня, которые не видны ни в scoring, ни в словаре.

Здесь проверяется ПОЛИТИКА движка, а не эвристики отдельных детекторов: ни один тест не
пришпиливает «в этом протоколе N дефектов», потому что детекторы будут меняться, а суд
над ними идёт в `research/` на размеченном корпусе и на независимом бенчмарке. Здесь —
только то, что обязано выполняться при ЛЮБОЙ реализации детекторов.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pytest

from protocol_quality.contracts import Dictionary, ProtocolDoc
from protocol_quality.dictionary import load_dictionary
from protocol_quality.light.engine import StubLightEngine
from protocol_quality.scoring import score_criteria

REPO_ROOT = Path(__file__).resolve().parents[1]
STAMP = "2026-07-22T00:00:00Z"

#: Семь разделов, которые движок читает, плюс метаданные.
SECTION_FIELDS = (
    "complaints",
    "anamnesis",
    "examination",
    "main_diagnosis",
    "lab",
    "instrumental",
    "medications",
)


@pytest.fixture(scope="module")
def dictionary() -> Dictionary:
    with warnings.catch_warnings():
        # Разрыв на 59 баллах известен и предупреждает при каждой загрузке.
        warnings.simplefilter("ignore", RuntimeWarning)
        return load_dictionary(REPO_ROOT / "data" / "dictionary.json")


@pytest.fixture(scope="module")
def filled_values() -> dict[str, Any]:
    fixture = json.loads(
        (REPO_ROOT / "data" / "fixtures" / "protocol.example.json").read_text("utf-8")
    )
    return fixture["values"]


@pytest.fixture
def blank_values(filled_values: dict[str, Any]) -> dict[str, Any]:
    """Нетронутый бланк — то, что даёт кнопка «создать с нуля»."""
    return {key: "" for key in filled_values}


def doc(values: dict[str, Any]) -> ProtocolDoc:
    return ProtocolDoc(
        id="t", title="t", created_at=STAMP, updated_at=STAMP, values=values
    )


def analyze(values: dict[str, Any], dictionary: Dictionary):
    return StubLightEngine().analyze(doc(values), dictionary)


def test_every_emitted_code_exists_in_the_closed_dictionary(
    filled_values: dict[str, Any], blank_values: dict[str, Any], dictionary: Dictionary
) -> None:
    """Словарь ЗАКРЫТ — §7 ТЗ. Движок не вправе выдумать код.

    Это главный контракт уровня: заказчик сравнивает наши формулировки со своим списком
    посимвольно, и выдуманный код не просто не засчитается — он покажет эксперту текст,
    которого нет в согласованном справочнике.
    """
    known = {d.code: d for d in dictionary.defects}

    for values in (filled_values, blank_values):
        for defect in analyze(values, dictionary):
            assert defect.code in known, f"выдуман код {defect.code!r}"
            definition = known[defect.code]
            # Тяжесть и критерий берутся из словаря, а не решаются детектором: иначе один
            # код весил бы по-разному в зависимости от того, кто его нашёл.
            assert defect.severity == definition.severity
            assert defect.criterion_id == definition.criterion_id


def test_a_blank_protocol_leaves_no_criterion_green(
    blank_values: dict[str, Any], dictionary: Dictionary
) -> None:
    """Документ, которого никто не писал, не может быть признан правильным.

    Ловушка здесь неочевидная: «Лекарственные средства», «Лабораторные» и
    «Инструментальные» проверяются обходом назначений, а у пустого раздела назначений нет
    — то есть обходить нечего и придраться не к чему. Раньше это давало пустому протоколу
    полный вес по самому дорогому критерию (35 баллов) и зелёную галочку. Ловит это
    presence, и потому он идёт в реестре первым.
    """
    results = score_criteria(analyze(blank_values, dictionary), dictionary)

    assert [r.id for r in results if r.status == "зелёный"] == []
    assert all(r.earned < r.weight for r in results)


def test_an_empty_section_yields_exactly_one_defect(
    filled_values: dict[str, Any], dictionary: Dictionary
) -> None:
    """ИНВАРИАНТ ШЛЮЗА, подтверждённый на 319 случаях из 319 без исключений.

    Когда раздел пуст, эталон ставит ровно один дефект — presence — и никогда второго.
    Значит остальные детекторы обязаны молчать: «сокращения» и «требует детализации»,
    навешенные на пустоту, это гарантированные ложные срабатывания, а точность здесь
    дороже полноты.
    """
    for field in SECTION_FIELDS:
        values = dict(filled_values)
        values[field] = ""

        criterion_defects = [
            d
            for d in analyze(values, dictionary)
            if d.criterion_id == _criterion_of(field, dictionary)
        ]
        assert len(criterion_defects) == 1, (
            f"на пустом разделе {field!r} выдано {len(criterion_defects)} дефектов: "
            f"{[d.code for d in criterion_defects]}"
        )
        assert criterion_defects[0].severity == "красный"


def _criterion_of(field: str, dictionary: Dictionary) -> str:
    """Поле формы -> id критерия. В нынешней схеме они совпадают по имени."""
    known = {c.id for c in dictionary.criteria}
    assert field in known, f"поле {field!r} не привязано к критерию"
    return field


def test_findings_are_stable_across_identical_runs(
    filled_values: dict[str, Any], dictionary: Dictionary
) -> None:
    """Ключи React должны переживать повторный анализ.

    Лёгкий уровень пересчитывается на каждое нажатие клавиши. Если id находки зависят от
    счётчика, а не от содержимого, список дефектов перерисовывается целиком при каждом
    вводе и мигает под руками у врача.
    """
    first = [(d.id, d.code) for d in analyze(filled_values, dictionary)]
    second = [(d.id, d.code) for d in analyze(filled_values, dictionary)]

    assert first == second


def test_a_broken_check_does_not_take_down_the_tier(
    filled_values: dict[str, Any], dictionary: Dictionary
) -> None:
    """Падение одной проверки стоит её находок, а не всего уровня.

    Потерять эвристику — плохой день; потерять весь лёгкий уровень, пока врач печатает, —
    сломанный продукт.
    """

    class Exploding:
        name = "exploding"

        def run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list:
            raise RuntimeError("нарочно")

    from protocol_quality.light.checks import CHECK_REGISTRY

    engine = StubLightEngine(checks=(Exploding(), *CHECK_REGISTRY))
    survived = engine.analyze(doc(filled_values), dictionary)

    assert survived == analyze(filled_values, dictionary)
