"""Свойства раскладки клинического пути K29 на протокол.

Тесты проверяют ПОЛИТИКУ узлов, а не эвристики детекторов: сами дефекты считает движок
`protocol_quality.light`, а `pathway.compute_state` только инвертирует их в статусы шагов.
Поэтому там, где нужен реальный дефект (осмотр без живота, сокращения в фикстуре), он
берётся из живого `StubLightEngine`, а не выдумывается — тест остаётся честным при любой
реализации детекторов, пока держится контракт «пусто -> pending, дефект -> attention,
чисто -> done».
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pytest

from protocol_quality.contracts import Defect, Dictionary, ProtocolDoc
from protocol_quality.dictionary import load_dictionary
from protocol_quality.light.engine import StubLightEngine
from protocol_quality.pathway import (
    GATE_NODE_ID,
    Pathway,
    compute_state,
    is_gastritis,
    load_pathway,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STAMP = "2026-07-23T00:00:00Z"

#: Ожидаемый порядок узлов графа — приём идёт сверху вниз.
EXPECTED_NODE_IDS = (
    "complaints",
    "anamnesis",
    "examination",
    "main_diagnosis",
    "hp_diagnostics",
    "therapy",
    "eradication_control",
)


@pytest.fixture(scope="module")
def dictionary() -> Dictionary:
    with warnings.catch_warnings():
        # Разрыв на 59 баллах известен и предупреждает при каждой загрузке словаря.
        warnings.simplefilter("ignore", RuntimeWarning)
        return load_dictionary(REPO_ROOT / "data" / "dictionary.json")


@pytest.fixture(scope="module")
def pathway() -> Pathway:
    return load_pathway(REPO_ROOT / "data" / "pathways" / "k29.json")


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


def _analyze(values: dict[str, Any], dictionary: Dictionary) -> list[Defect]:
    doc = ProtocolDoc(id="t", title="t", created_at=STAMP, updated_at=STAMP, values=values)
    return StubLightEngine().analyze(doc, dictionary)


def _state(values: dict[str, Any], dictionary: Dictionary, pathway: Pathway):
    return compute_state(values, _analyze(values, dictionary), dictionary, pathway)


# --- is_gastritis -------------------------------------------------------------


@pytest.mark.parametrize(
    ("icd10", "expected"),
    [
        ("Хронический гастрит (K29.3)", True),   # латинская K, с подрубрикой
        ("Гастрит неуточнённый (K29.7)", True),
        ("Гастрит (К29.5)", True),               # кириллическая К — так путают в выгрузках
        ("K29", True),                           # рубрика без подрубрики
        ("Пневмония (J18)", False),
        ("", False),
        ("K290 без скобок", False),              # не должно ловить K290 как K29
    ],
)
def test_is_gastritis(icd10: str, expected: bool) -> None:
    assert is_gastritis(icd10) is expected


# --- Пустой протокол ----------------------------------------------------------


def test_blank_protocol_locks_everything_after_diagnosis(
    blank_values: dict[str, Any], dictionary: Dictionary, pathway: Pathway
) -> None:
    """Без диагноза граф свёрнут: всё после узла-диагноза заблокировано, прогресс 0.

    Заказчик описал это состояние прямо — «поставьте диагноз», а не полузаготовка графа.
    """
    state = _state(blank_values, dictionary, pathway)

    gate_order = next(n.order for n in state.nodes if n.id == GATE_NODE_ID)
    after_gate = [n for n in state.nodes if n.order > gate_order]

    assert after_gate, "в графе должны быть узлы после диагноза"
    assert all(n.status == "locked" for n in after_gate)
    # До диагноза включительно — pending: разделы пусты, но узлы не заблокированы.
    up_to_gate = [n for n in state.nodes if n.order <= gate_order]
    assert all(n.status == "pending" for n in up_to_gate)
    assert state.progress == 0.0
    assert state.active_id == "complaints"


# --- Заполненная фикстура -----------------------------------------------------


def test_filled_fixture_mixes_done_and_attention(
    filled_values: dict[str, Any], dictionary: Dictionary, pathway: Pathway
) -> None:
    """Реальная строка №16: часть шагов пройдена, часть требует внимания.

    Все семь разделов заполнены и диагноз группы K29 поставлен, поэтому ни одного pending
    и ни одного locked быть не должно — только done и attention. active_id — первый шаг,
    который ещё не done.
    """
    state = _state(filled_values, dictionary, pathway)
    statuses = [n.status for n in state.nodes]

    assert "done" in statuses
    assert "attention" in statuses
    assert "pending" not in statuses
    assert "locked" not in statuses

    # Диагноз K29 заполнен и без дефектов -> шаг пройден, граф раскрыт.
    by_id = {n.id: n for n in state.nodes}
    assert by_id["main_diagnosis"].status == "done"

    # active_id — ПЕРВЫЙ узел не в статусе done (узлы уже отсортированы по order).
    first_unfinished = next(n.id for n in state.nodes if n.status != "done")
    assert state.active_id == first_unfinished
    assert state.active_id is not None


# --- Узел с дефектом ----------------------------------------------------------


def test_examination_defect_becomes_attention_with_detector_message(
    blank_values: dict[str, Any], dictionary: Dictionary, pathway: Pathway
) -> None:
    """Осмотр без описания живота: узел «Осмотр» -> attention, подсказка = слова детектора.

    Это и есть инверсия движка: детектор «местный статус описан частично» разворачивается
    в конкретную подсказку врачу, дословно его сообщением, а не абстрактным «заполните».
    """
    values = dict(blank_values)
    values["examination"] = "Язык влажный, обложен налётом. Печень у края рёберной дуги."

    defects = _analyze(values, dictionary)
    exam_defects = [d for d in defects if d.criterion_id == "examination"]
    assert exam_defects, "детектор должен найти дефект осмотра без живота"

    state = compute_state(values, defects, dictionary, pathway)
    exam_node = next(n for n in state.nodes if n.id == "examination")

    assert exam_node.status == "attention"
    assert exam_node.hint == exam_defects[0].message


# --- Валидность графа ---------------------------------------------------------


def test_graph_loads_and_is_valid(pathway: Pathway, dictionary: Dictionary) -> None:
    """Граф загружается, и каждый criterion_id/criteria существует в словаре.

    Узел, привязанный к несуществующему критерию, — это шаг, статус которого движок никогда
    не посчитает: он навсегда останется pending. Ловим это на загрузке, а не в проде.
    """
    assert pathway.schema_version == 1
    assert pathway.icd_prefix == "K29"
    assert tuple(n.id for n in pathway.nodes) == EXPECTED_NODE_IDS
    assert [n.order for n in pathway.nodes] == list(range(1, len(EXPECTED_NODE_IDS) + 1))

    known = {c.id for c in dictionary.criteria}
    for node in pathway.nodes:
        assert node.criterion_id in known, f"узел {node.id}: критерий {node.criterion_id!r} не в словаре"
        for criterion_id in node.criteria:
            assert criterion_id in known, (
                f"узел {node.id}: критерий {criterion_id!r} из criteria не в словаре"
            )

    by_id = {n.id: n for n in pathway.nodes}
    # Узел диагностики H. pylori охватывает оба раздела «лаб + инстр» — этого требует ТЗ.
    assert by_id["hp_diagnostics"].criteria == ("lab", "instrumental")
    # Варианты из схемы КР приложены там, где ТЗ их просит.
    assert by_id["hp_diagnostics"].options
    assert by_id["therapy"].options

    # Сырые узлы не несут посчитанного статуса — он появляется только в compute_state.
    assert all(n.status == "pending" for n in pathway.nodes)


# --- Ворота диагноза (бонус к пяти требуемым сценариям) -----------------------


def test_non_k29_diagnosis_keeps_path_collapsed(
    blank_values: dict[str, Any], dictionary: Dictionary, pathway: Pathway
) -> None:
    """Диагноз поставлен, но не из K29 — путь этого модуля неприменим и остаётся свёрнут.

    Узел-диагноз при этом не done (нужен именно K29), а всё после него — locked.
    """
    values = dict(blank_values)
    values["icd10"] = "Пневмония (J18)"
    values["main_diagnosis"] = "Внебольничная пневмония нижней доли справа"

    state = _state(values, dictionary, pathway)
    by_id = {n.id: n for n in state.nodes}

    assert by_id["main_diagnosis"].status != "done"
    gate_order = by_id[GATE_NODE_ID].order
    assert all(n.status == "locked" for n in state.nodes if n.order > gate_order)
