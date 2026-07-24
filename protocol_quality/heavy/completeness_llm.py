"""Тяжёлый уровень: семантическая сверка ПОЛНОТЫ разделов локальной LLM.

Портирует выигравший на независимых бенчмарках подход из `research/completeness_llm.py`
в продукт. Формальные правила (`light.completeness`) на честном бенчмарке разваливаются
(анамнез 1.000 на корпусе против 0.426 вне его, recall 0.026 на пограничных примерах):
задача требует ПРОЧИТАТЬ текст и понять, сказано ли по существу, а не совпали ли слова.

## Модель ИЗВЛЕКАЕТ, правило РЕШАЕТ

Модель не отвечает «есть ли дефект». Она извлекает факты — какие жалобы и их
характеристики названы, какие оси анамнеза раскрыты, отражено ли предшествующее лечение,
какие органы описаны содержательно, — а вердикт выносит явный порог поверх структуры.
Три практические причины (те же, что в research):

* **Проверяемость (§13 ТЗ, человек в контуре).** «Дефект, потому что описан только язык,
  а живот и печень не осмотрены» эксперт может оспорить; «модель так решила» — нет.
* **Настраиваемость.** Порог живёт в коде, а не в промпте: меняется без повторного
  прогона модели.
* **Устойчивость.** Извлечь перечень проще, чем вынести оценку, и на этом модель
  ошибается реже.

## Место в пайплайне

Это ТЯЖЁЛЫЙ уровень: ~1.35 с на запрос в прогретом состоянии, четыре запроса на протокол.
Работает по кнопке «Проверить»/расфокусу, а НЕ на каждое нажатие. Пустой раздел сюда не
заходит — им владеет `presence` (ровно один дефект на пустоту, инвариант эталона). Коды,
которые эмитит этот детектор (D36/D42/D46/D60), он ВЛАДЕЕТ на тяжёлом уровне: `RagHeavyEngine`
отдаёт их ему, а не генеративному выбору из словаря, чтобы не было двух чипов на один дефект.

`think=False` и `temperature=0` — как в остальном тяжёлом тире: рассуждающая модель без
`think=False` отдаёт пустой видимый ответ, а вывод эксперту обязан быть детерминированным.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Callable, Mapping

from protocol_quality.contracts import (
    Anchor,
    Defect,
    DefectDef,
    Dictionary,
    ProtocolDoc,
    TierId,
)

logger = logging.getLogger(__name__)

TIER: TierId = "heavy"

#: Системная реплика: только факты из текста, без оценки — оценку выносит порог.
_RULE = (
    "Ты — врач-эксперт по качеству медицинской документации. Отвечай ТОЛЬКО фактами из "
    "текста. Не додумывай то, чего в нём нет, и не оценивай качество — оценку сделают "
    "без тебя."
)

# --- Схемы извлечения (structured output) -------------------------------------

_SCHEMA_COMPLAINTS = {
    "type": "object",
    "properties": {
        "жалобы": {"type": "array", "items": {"type": "string"},
                   "description": "разные по существу жалобы, без синонимов"},
        "характеристики": {"type": "array", "items": {"type": "string"},
                           "description": "локализация, характер, время, интенсивность, длительность, провоцирующие факторы"},
    },
    "required": ["жалобы", "характеристики"],
}

_SCHEMA_ANAMNESIS = {
    "type": "object",
    "properties": {
        "начало": {"type": "boolean", "description": "указано, КОГДА началось заболевание"},
        "развитие": {"type": "boolean", "description": "описано, КАК протекало, динамика"},
        "обследование": {"type": "boolean", "description": "сказано, чем обследовались, ИЛИ явно что не обследовались"},
        "лечение": {"type": "boolean", "description": "сказано, чем лечились и с каким эффектом, ИЛИ явно что не лечились"},
    },
    "required": ["начало", "развитие", "обследование", "лечение"],
}

_SCHEMA_THERAPY = {
    "type": "object",
    "properties": {
        "упомянуто_лечение": {
            "type": "boolean",
            "description": "сказано ли хоть что-то о предшествующем лечении, включая явный отказ или его отсутствие",
        },
        "цитата": {"type": "string", "description": "фрагмент текста, на котором основан вывод; пустая строка если нет"},
    },
    "required": ["упомянуто_лечение", "цитата"],
}

_SCHEMA_EXAM = {
    "type": "object",
    "properties": {
        "язык": {"type": "boolean", "description": "описан ли язык СОДЕРЖАТЕЛЬНО, а не просто упомянут"},
        "живот": {"type": "boolean", "description": "описана ли пальпация живота содержательно"},
        "печень": {"type": "boolean", "description": "описана ли печень содержательно"},
        "общее_состояние": {"type": "boolean"},
        "кожные_покровы": {"type": "boolean"},
    },
    "required": ["язык", "живот", "печень", "общее_состояние", "кожные_покровы"],
}

# --- Промпты (по одному на подзадачу) -----------------------------------------

_P_COMPLAINTS = (
    "Перечисли жалобы пациента и их характеристики.\n\n"
    "ЖАЛОБЫ — разные по существу ощущения. «Боль и жжение» в одном месте — ОДНА "
    "жалоба, названная двумя словами. «Боль и тяжесть» — ДВЕ разные.\n"
    "ХАРАКТЕРИСТИКИ — локализация, характер, время появления, интенсивность (в том "
    "числе по шкале ВАШ), длительность, провоцирующие и облегчающие факторы.\n\n"
    "Раздел «Жалобы»:\n{text}"
)

_P_ANAMNESIS = (
    "Определи, какие сведения РАСКРЫТЫ в анамнезе. Ось считается раскрытой, только "
    "если несёт конкретный факт.\n\n"
    "ВАЖНО: «длительность не помнит», «обследовалась, результаты не предоставила», "
    "«лечение принимала, названия не помнит» — это НЕ раскрытые оси. Слово есть, "
    "факта нет.\n"
    "А вот явное отрицание — «не обследовался», «лечения не получал», «от ЭГДС "
    "отказалась» — ось ЗАКРЫВАЕТ: врач спросил и зафиксировал ответ.\n"
    "План на будущее — «планируется ЭГДС», «направлен на обследование» — ось НЕ "
    "закрывает.\n\n"
    "Раздел «Анамнез текущего заболевания»:\n{text}"
)

_P_THERAPY = (
    "Сказано ли в тексте что-либо о ПРЕДШЕСТВУЮЩЕМ лечении заболевания?\n\n"
    "Засчитывается ЛЮБОЕ упоминание, включая отрицательное: назначенная врачом "
    "терапия, самостоятельный приём, отказ от лечения, «лечение не получал», "
    "«препаратов не принимает».\n"
    "НЕ засчитывается: лечение ДРУГИХ заболеваний, не связанных с текущим; планы на "
    "будущее лечение.\n\n"
    "Раздел «Анамнез текущего заболевания»:\n{text}"
)

_P_EXAM = (
    "Определи, какие органы и системы описаны в осмотре СОДЕРЖАТЕЛЬНО.\n\n"
    "Содержательно — значит сказано, ЧТО именно обнаружено: «язык обложен белым "
    "налётом», «живот мягкий, безболезненный», «печень у края рёберной дуги».\n"
    "Формальное упоминание без результата — «живот осмотрен», «печень пальпируется» "
    "без описания — НЕ считается описанным.\n\n"
    "Раздел «Осмотр»:\n{text}"
)

# --- Пороги: структура -> вердикт (defect?, обоснование) ----------------------


def _verdict_complaints(x: Mapping[str, Any]) -> tuple[bool, str]:
    n_c = len(x.get("жалобы") or [])
    n_f = len(x.get("характеристики") or [])
    if n_c >= 2:
        return False, f"названо жалоб: {n_c}"
    if n_c == 1 and n_f >= 3:
        return False, f"одна жалоба, но характеристик: {n_f}"
    return True, f"жалоб {n_c}, характеристик {n_f} — детализация недостаточна"


def _verdict_anamnesis(x: Mapping[str, Any]) -> tuple[bool, str]:
    axes = {"начало": "когда началось", "развитие": "динамика",
            "обследование": "обследование", "лечение": "лечение"}
    missing = [label for key, label in axes.items() if not x.get(key)]
    if len(missing) >= 2:
        return True, "не раскрыто: " + ", ".join(missing)
    return False, f"раскрыто осей: {4 - len(missing)} из 4"


def _verdict_therapy(x: Mapping[str, Any]) -> tuple[bool, str]:
    if x.get("упомянуто_лечение"):
        return False, "лечение отражено"
    return True, "о предшествующем лечении не сказано ничего"


def _verdict_exam(x: Mapping[str, Any]) -> tuple[bool, str]:
    profile = {"язык": "язык", "живот": "живот", "печень": "печень"}
    missing = [label for key, label in profile.items() if not x.get(key)]
    if missing:
        return True, "не описаны профильные органы: " + ", ".join(missing)
    return False, "профильные органы описаны"


class _Sub:
    """Одна подзадача полноты: раздел формы, код словаря, промпт, схема, порог."""

    __slots__ = ("field", "code", "prompt", "schema", "verdict")

    def __init__(self, field: str, code: str, prompt: str, schema: dict[str, Any],
                 verdict: Callable[[Mapping[str, Any]], tuple[bool, str]]) -> None:
        self.field = field
        self.code = code
        self.prompt = prompt
        self.schema = schema
        self.verdict = verdict


#: Порядок и владение: каждый код (D36/D42/D46/D60) закрывается ровно одной подзадачей.
SUBTASKS: tuple[_Sub, ...] = (
    _Sub("complaints", "D60", _P_COMPLAINTS, _SCHEMA_COMPLAINTS, _verdict_complaints),
    _Sub("anamnesis", "D46", _P_ANAMNESIS, _SCHEMA_ANAMNESIS, _verdict_anamnesis),
    _Sub("anamnesis", "D42", _P_THERAPY, _SCHEMA_THERAPY, _verdict_therapy),
    _Sub("examination", "D36", _P_EXAM, _SCHEMA_EXAM, _verdict_exam),
)

#: Коды, которыми владеет этот детектор на тяжёлом уровне. `RagHeavyEngine` не отдаёт их
#: генеративному выбору из словаря — иначе два чипа на один дефект.
OWNED_CODES: frozenset[str] = frozenset(s.code for s in SUBTASKS)

PresenceGate = Callable[[str, str], bool]


def _blank(criterion: str, text: str) -> bool:
    return not text.strip()


def _text(values: Mapping[str, Any], field: str) -> str:
    value = values.get(field)
    return value if isinstance(value, str) else ""


def _defect(definition: DefectDef, reason: str, field: str, text: str,
            quote: str = "") -> Defect:
    """Собрать `Defect`: тяжесть и критерий ИЗ СЛОВАРЯ, обоснование — из порога."""
    anchor: Anchor | None = None
    if quote:
        start = text.find(quote)
        if start >= 0:
            anchor = Anchor(field_id=field, start=start, end=start + len(quote), quote=quote)
    message = f"{definition.label.split(':', 1)[-1].strip()} — {reason}"
    digest = hashlib.sha1(
        f"{TIER}|{definition.code}|{reason}".encode("utf-8")
    ).hexdigest()[:8]
    return Defect(
        id=f"h-{definition.code.lower()}-{digest}",
        code=definition.code,
        criterion_id=definition.criterion_id,
        severity=definition.severity,
        tier=TIER,
        message=message,
        anchor=anchor,
        data={},
    )


class CompletenessLlmCheck:
    """Семантическая сверка полноты локальной LLM. Тяжёлый уровень.

    Интерфейс как у RAG-суб-движков: `analyze_with_client(protocol, dictionary, client)`,
    чтобы делить одну `llm.session` со всем тяжёлым тиром (холодный старт — один раз).
    """

    name = "completeness_llm"

    def __init__(self, is_absent: PresenceGate = _blank, max_tokens: int = 500) -> None:
        self._is_absent = is_absent
        self._max_tokens = max_tokens

    def analyze_with_client(
        self, protocol: ProtocolDoc, dictionary: Dictionary, client: Any
    ) -> list[Defect]:
        values: Mapping[str, Any] = protocol.values or {}
        by_code = {d.code: d for d in dictionary.defects}
        defects: list[Defect] = []

        for sub in SUBTASKS:
            text = _text(values, sub.field)
            if self._is_absent(sub.field, text):
                continue  # пустой раздел — им владеет presence
            definition = by_code.get(sub.code)
            if definition is None:
                logger.warning("код %s отсутствует в словаре — подзадача пропущена", sub.code)
                continue
            try:
                extracted, _ms = client.json(
                    sub.prompt.format(text=text), sub.schema,
                    system=_RULE, max_tokens=self._max_tokens,
                )
            except Exception:
                logger.exception("LLM-полнота: сбой на %s (%s)", sub.code, protocol.id)
                continue
            if not isinstance(extracted, Mapping):
                continue
            is_defect, reason = sub.verdict(extracted)
            if not is_defect:
                continue
            quote = str(extracted.get("цитата") or "").strip()
            defects.append(_defect(definition, reason, sub.field, text, quote))

        return defects


__all__ = ["CompletenessLlmCheck", "OWNED_CODES", "SUBTASKS", "TIER"]
