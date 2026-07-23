"""Клинический путь K29 — статусы узлов графа для «Ассистента врача».

Второй продукт кейса на том же движке, что и супервайзерский инструмент. Супервайзер
подсвечивает дефекты постфактум; «Ассистент врача» ведёт по клиническому пути в моменте
приёма. Механически это ОДИН И ТОТ ЖЕ детектор, развёрнутый наизнанку:

    дефект «раздел пуст»          ->  подсказка «заполните раздел»       (expects)
    дефект «осмотр частичный»      ->  подсказка «опишите живот»          (defect.message)
    дефектов по разделу нет        ->  шаг пройден                        (done)

Здесь НЕТ детекторов и НЕТ клинической логики — они уже написаны в `protocol_quality.light`.
Этот модуль только читает готовый список `Defect` (его посчитал движок) и раскладывает его
на узлы графа, объявленного данными в `data/pathways/k29.json`. Граница ответственности та
же, что у `scoring`: движок находит дефекты, а превращение их в представление — отдельная
чистая функция.

ГОРЯЧИЙ ПУТЬ. `compute_state` вызывается на каждый debounced-пересчёт, пока врач печатает,
поэтому в ней НЕТ I/O: граф читается один раз через `load_pathway` (кэш по mtime), а сама
раскладка — арифметика над уже посчитанными дефектами плюс дешёвый `presence.detect_absence`.

РАСШИРЕНИЯ СХЕМЫ УЗЛА относительно ТЗ, оба продиктованы самим ТЗ и клинрекомендациями:
  * `criteria` — узел может охватывать НЕСКОЛЬКО разделов протокола. Нужен ровно одному узлу,
    `hp_diagnostics` («лаб + инстр» по ТЗ). Для остальных `criteria == (criterion_id,)` и в
    JSON не пишется. Все элементы `criteria` обязаны существовать в словаре — это проверяет
    тест графа.
  * семантика «или» для многокритериального узла. Диагностика H. pylori по клинрекомендациям
    выполнена, если назначено ЛИБО неинвазивное (лаб), ЛИБО инвазивное (инстр) исследование —
    достаточно одного. Поэтому многокритериальный узел считается done, как только ХОТЯ БЫ один
    его раздел заполнен и без дефектов. Односоставные узлы работают ровно по ТЗ.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Mapping

from protocol_quality.contracts import Defect, Dictionary
from protocol_quality.light import presence

__all__ = [
    "GATE_NODE_ID",
    "NodeStatus",
    "Pathway",
    "PathwayNode",
    "PathwayState",
    "compute_state",
    "is_gastritis",
    "load_pathway",
]

#: Статус узла графа.
#:   pending   — раздел пуст, шаг ещё не сделан; подсказка = что ожидается (expects).
#:   attention — раздел заполнен, но детектор нашёл дефект; подсказка = сообщение детектора.
#:   done      — раздел заполнен, дефектов нет; шаг пройден.
#:   locked    — узел после диагноза, а диагноз группы K29 ещё не поставлен: граф свёрнут.
NodeStatus = Literal["pending", "attention", "done", "locked"]

#: id узла-ворот. До тех пор пока он не done по критерию «поставлен диагноз K29», всё, что
#: идёт после него по order, показывается свёрнутым (locked).
GATE_NODE_ID = "main_diagnosis"

#: Подсказка на свёрнутых узлах. Заказчик описал это состояние как «поставьте диагноз».
LOCK_HINT = "Поставьте диагноз группы K29 — путь развернётся автоматически"

#: Поле метаданных с кодом и наименованием МКБ-10, строка вида «Хронический гастрит (K29.3)».
ICD10_FIELD = "icd10"


@dataclass(frozen=True, slots=True)
class PathwayNode:
    """Один шаг клинического пути.

    Статические поля (`id`..`order`, `criteria`) приходят из `data/pathways/k29.json`.
    Вычисляемые (`status`, `hint`) проставляет `compute_state`; в сыром графе они несут
    нейтральные значения по умолчанию и переопределяются при каждом пересчёте.

    `criterion_id` — основной раздел, к которому привязан узел (по нему клиент делает
    ссылку/скролл к полю формы). `criteria` — все разделы, влияющие на статус узла; по
    умолчанию это ровно `(criterion_id,)`. См. модульный docstring про многокритериальные
    узлы и семантику «или».
    """

    id: str
    title: str
    criterion_id: str
    expects: str
    templates: tuple[str, ...]
    options: tuple[dict[str, Any], ...]
    order: int
    criteria: tuple[str, ...]
    status: NodeStatus = "pending"
    hint: str = ""

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> "PathwayNode":
        criterion_id = str(raw["criterion_id"])
        criteria = raw.get("criteria")
        return cls(
            id=str(raw["id"]),
            title=str(raw["title"]),
            criterion_id=criterion_id,
            expects=str(raw.get("expects", "")),
            templates=tuple(str(t) for t in raw.get("templates") or ()),
            options=tuple(dict(o) for o in raw.get("options") or ()),
            order=int(raw["order"]),
            criteria=tuple(str(c) for c in criteria) if criteria else (criterion_id,),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "criterion_id": self.criterion_id,
            "criteria": list(self.criteria),
            "expects": self.expects,
            "templates": list(self.templates),
            "options": [dict(o) for o in self.options],
            "order": self.order,
            "status": self.status,
            "hint": self.hint,
        }


@dataclass(frozen=True, slots=True)
class Pathway:
    """Сырой граф клинического пути — то, что лежит в `k29.json`, без привязки к протоколу.

    `nodes` уже отсортированы по `order`. Их `status`/`hint` — значения по умолчанию:
    осмысленные статусы появляются только в `PathwayState`, который строит `compute_state`.
    """

    schema_version: int
    icd_prefix: str
    title: str
    nodes: tuple[PathwayNode, ...]

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> "Pathway":
        nodes = tuple(
            sorted(
                (PathwayNode.from_raw(n) for n in raw.get("nodes") or ()),
                key=lambda n: n.order,
            )
        )
        return cls(
            schema_version=int(raw.get("schema_version", 1)),
            icd_prefix=str(raw.get("icd_prefix", "")),
            title=str(raw.get("title", "")),
            nodes=nodes,
        )


@dataclass(frozen=True, slots=True)
class PathwayState:
    """Раскладка графа на конкретный протокол.

    `icd` — строка МКБ-10 из протокола. `nodes` — те же узлы, но с посчитанными
    `status`/`hint`. `active_id` — первый узел не в статусе done (то, чем врачу заняться
    сейчас), либо None когда весь путь пройден. `progress` — доля пройденных узлов, 0..1.
    """

    icd: str
    nodes: tuple[PathwayNode, ...]
    active_id: str | None
    progress: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "icd": self.icd,
            "active_id": self.active_id,
            "progress": self.progress,
            "nodes": [n.to_dict() for n in self.nodes],
        }


# --- Загрузка графа -----------------------------------------------------------

#: Разобранные графы, ключ — (путь, mtime_ns, размер). Идентичность файла в ключе, а не
#: только путь, чтобы правка `k29.json` подхватывалась без перезапуска и чтобы тест,
#: подсунувший другой граф под тем же именем, не получил закэшированный старый. `Pathway`
#: заморожен и держит только кортежи — делить один экземпляр между вызовами безопасно.
_CACHE: dict[tuple[str, int, int], Pathway] = {}


def load_pathway(path: str | Path) -> Pathway:
    """Прочитать и закэшировать сырой граф клинического пути.

    Единственная функция с I/O в модуле; `compute_state` работает уже над результатом.
    """
    resolved = Path(path)
    stat = resolved.stat()
    key = (str(resolved), stat.st_mtime_ns, stat.st_size)

    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    raw = json.loads(resolved.read_text(encoding="utf-8"))
    pathway = Pathway.from_raw(raw)
    _CACHE[key] = pathway
    return pathway


# --- МКБ-10 -------------------------------------------------------------------

#: K29 в строке диагноза. Кириллическая «К» и латинская «K» неразличимы на глаз и
#: путаются в реальных выгрузках, поэтому обе принимаются. Подрубрика необязательна:
#: встречается и «(K29)», и «(K29.3)». Границы не дают «K290»/«BK29» пройти за K29.
_K29_RE = re.compile(r"(?<![0-9A-Za-zА-Яа-яЁё])[KК]\s*29(?:\.\d)?(?![0-9])")


def is_gastritis(icd10_text: str) -> bool:
    """K29 в строке «Хронический гастрит (K29.3)» — путь этого модуля применим.

    Пусто -> False. Диагноз не из рубрики K29 («Пневмония (J18)») -> False.
    """
    if not icd10_text:
        return False
    return _K29_RE.search(icd10_text) is not None


# --- Раскладка ----------------------------------------------------------------


def _text(values: Mapping[str, Any], field_id: str) -> str:
    """Сырой текст скалярного поля; отсутствующий ключ == «не заполнено» == пусто."""
    value = values.get(field_id)
    return value if isinstance(value, str) else ""


def _criterion_status(
    criterion_id: str,
    values: Mapping[str, Any],
    by_criterion: Mapping[str, list[Defect]],
) -> tuple[NodeStatus, str | None]:
    """Инверсия движка для одного раздела.

    Порядок проверок держит инвариант эталона: у пустого раздела presence ставит РОВНО
    один (красный) дефект и никогда второго, поэтому пустоту проверяем ПЕРВОЙ и трактуем
    как pending — presence-дефект на неё не превращаем в attention. Заполненный раздел с
    любым дефектом -> attention с сообщением детектора; заполненный и чистый -> done.
    """
    text = _text(values, criterion_id)
    if presence.detect_absence(criterion_id, text).absent:
        return "pending", None
    defects = by_criterion.get(criterion_id, [])
    if defects:
        return "attention", defects[0].message
    return "done", None


def _gate_status(
    node: PathwayNode,
    values: Mapping[str, Any],
    by_criterion: Mapping[str, list[Defect]],
    gastritis: bool,
) -> tuple[NodeStatus, str]:
    """Узел-диагноз. done только когда icd10 содержит K29 И диагноз заполнен И нет дефектов.

    Заполненный диагноз с дефектом кодировки -> attention (путь при этом уже раскрыт, см.
    `_is_diagnosis_set`). Заполненный, но не K29 -> pending: для этого пути диагноз ещё не
    поставлен, подсказка объясняет, что нужен K29.
    """
    text = _text(values, node.criterion_id)
    if presence.detect_absence(node.criterion_id, text).absent:
        return "pending", node.expects
    defects = by_criterion.get(node.criterion_id, [])
    if defects:
        return "attention", defects[0].message
    if not gastritis:
        return "pending", LOCK_HINT
    return "done", ""


def _node_status(
    node: PathwayNode,
    values: Mapping[str, Any],
    by_criterion: Mapping[str, list[Defect]],
    gastritis: bool,
) -> tuple[NodeStatus, str]:
    """Статус и подсказка одного узла (без учёта свёртки — её решает `compute_state`)."""
    if node.id == GATE_NODE_ID:
        return _gate_status(node, values, by_criterion, gastritis)

    per = [_criterion_status(c, values, by_criterion) for c in node.criteria]

    if len(per) == 1:
        status, hint = per[0]
        if status == "pending":
            return "pending", node.expects
        if status == "attention":
            return "attention", hint or node.expects
        return "done", ""

    # Многокритериальный узел — семантика «или»: достаточно одного заполненного и чистого
    # раздела (неинвазивная ИЛИ инвазивная диагностика H. pylori). done > attention > pending.
    if any(status == "done" for status, _ in per):
        return "done", ""
    attention = next((hint for status, hint in per if status == "attention"), None)
    if attention is not None:
        return "attention", attention
    return "pending", node.expects


def _is_diagnosis_set(
    values: Mapping[str, Any], gastritis: bool
) -> bool:
    """Раскрыт ли граф: поставлен диагноз группы K29.

    Достаточно того, что раздел диагноза заполнен И код относится к K29. Дефект кодировки
    НЕ свёртывает путь — врач уже поставил диагноз K29, граф ведёт дальше, а замечание к
    кодировке показывает сам узел-диагноз.
    """
    diagnosis_present = not presence.detect_absence(
        GATE_NODE_ID, _text(values, GATE_NODE_ID)
    ).absent
    return gastritis and diagnosis_present


def compute_state(
    values: Mapping[str, Any],
    defects: list[Defect],
    dictionary: Dictionary,
    pathway: Pathway,
) -> PathwayState:
    """Разложить дефекты движка на узлы графа. Чистая функция, без I/O.

    `dictionary` в раскладке напрямую не нужен (дефекты уже несут `criterion_id` и
    `message`), но остаётся в сигнатуре как единый контракт слоя анализа и на случай, когда
    подсказки начнут опираться на словарь. Аргументы не мутируются.
    """
    icd = _text(values, ICD10_FIELD)
    gastritis = is_gastritis(icd)
    diagnosis_set = _is_diagnosis_set(values, gastritis)

    by_criterion: dict[str, list[Defect]] = defaultdict(list)
    for defect in defects:
        by_criterion[defect.criterion_id].append(defect)

    gate_order = next(
        (n.order for n in pathway.nodes if n.id == GATE_NODE_ID), None
    )

    computed: list[PathwayNode] = []
    for node in pathway.nodes:
        after_gate = gate_order is not None and node.order > gate_order
        if after_gate and not diagnosis_set:
            computed.append(replace(node, status="locked", hint=LOCK_HINT))
            continue
        status, hint = _node_status(node, values, by_criterion, gastritis)
        computed.append(replace(node, status=status, hint=hint))

    active_id = next((n.id for n in computed if n.status != "done"), None)
    done = sum(1 for n in computed if n.status == "done")
    progress = round(done / len(computed), 3) if computed else 0.0

    return PathwayState(
        icd=icd, nodes=tuple(computed), active_id=active_id, progress=progress
    )
