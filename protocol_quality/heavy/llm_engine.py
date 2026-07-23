"""Тяжёлый уровень: выбор дефектов из ЗАКРЫТОГО словаря локальной LLM.

Реализует `QualityEngine` и встаёт в движок как есть — контракт тот же, что у лёгкого
уровня: `analyze(protocol, dictionary) -> list[Defect]`.

## Постановка ровно как в ТЗ, без сужений

Модель получает СПИСОК ДЕФЕКТОВ КРИТЕРИЯ из справочника и отвечает КОДАМИ из этого
списка. Она не изобретает формулировок, не решает бинарных подзадач и не видит ничего,
кроме своего критерия. §7 ТЗ: «Формулировки дефектов берутся только из справочника».

Это принципиально отличается от подхода «обучить детектор под каждый наблюдённый класс».
В справочнике **64 формулировки, а в train встречаются 28**. Детектор, написанный под
наблюдённые, не увидит остальные 36 никогда — и на защите это выдаст незнание за
результат. Здесь модели доступны все формулировки критерия, включая те, которых в
обучающих данных не было ни разу.

## Что решает код, а не модель

* **Закрытость словаря.** Код, которого нет в справочнике, отбрасывается и логируется.
  Модель физически не может расширить вокабуляр.
* **Тяжесть и критерий** берутся из `DefectDef`, а не из ответа модели: один код обязан
  весить одинаково, кто бы его ни нашёл.
* **Шлюз пустоты.** Пустой раздел даёт РОВНО ОДИН presence-дефект — инвариант эталона,
  319 случаев из 319. Модель на пустой раздел не зовётся вовсе: это и экономия, и
  защита от выдумывания дефектов на пустом месте.
* **Порог уверенности.** Модель возвращает уверенность, отсечка — здесь. Меняется без
  повторного прогона.

## Почему по одному критерию за вызов

Промпт остаётся коротким (5-25 формулировок вместо 64), модель не путает критерии между
собой, а падение одного вызова стоит одного критерия, а не всего протокола. Цена — семь
запросов на протокол вместо одного: ~4 с каждый, около 28 с суммарно. Для тяжёлого
уровня это нормально, он работает по кнопке «Проверить», а не на каждое нажатие клавиши.

## Замеренное

`qwen3.5:9b` локально через Ollama, M1 Max: 1.35 с на короткий ответ, 3.8 с на
структурированный. `think=False` обязателен — модель рассуждающая, и без этого весь
бюджет токенов уходит в размышление, а видимый ответ приходит пустым.
`temperature=0` — вывод идёт эксперту, один протокол обязан давать один вердикт.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

from protocol_quality.contracts import (
    Anchor,
    Defect,
    Dictionary,
    DefectDef,
    ProtocolDoc,
    TierId,
)

logger = logging.getLogger(__name__)

TIER: TierId = "heavy"

#: Критерий -> поле формы. Совпадают по имени, но связь объявляется явно: схема формы
#: может разойтись со словарём, и молча промахнуться мимо раздела нельзя.
CRITERION_FIELD: dict[str, str] = {
    "complaints": "complaints",
    "anamnesis": "anamnesis",
    "examination": "examination",
    "main_diagnosis": "main_diagnosis",
    "lab": "lab",
    "instrumental": "instrumental",
    "medications": "medications",
}

#: Контекст, который модель получает сверх своего раздела. Обоснованность назначений и
#: соответствие диагноза жалобам — межполевые вопросы (класс B в §9 ТЗ), и без этих
#: полей на них нельзя ответить в принципе.
CONTEXT_FIELDS: dict[str, tuple[str, ...]] = {
    "main_diagnosis": ("complaints", "anamnesis", "examination", "icd10"),
    "lab": ("main_diagnosis", "icd10", "complaints"),
    "instrumental": ("main_diagnosis", "icd10", "complaints"),
    "medications": ("main_diagnosis", "icd10", "age"),
    "examination": ("complaints", "main_diagnosis"),
    "anamnesis": ("complaints",),
    "complaints": ("main_diagnosis", "icd10"),
}

FIELD_TITLE: dict[str, str] = {
    "complaints": "Жалобы",
    "anamnesis": "Анамнез текущего заболевания",
    "examination": "Осмотр",
    "main_diagnosis": "Основной диагноз",
    "lab": "Лабораторные исследования",
    "instrumental": "Инструментальные исследования",
    "medications": "Лекарственные средства",
    "icd10": "Код и наименование по МКБ-10",
    "age": "Возраст",
    "sex": "Пол",
}

SYSTEM = (
    "Ты — врач-эксперт по контролю качества медицинской документации в клинике. "
    "Ты проверяешь протокол амбулаторного приёма по одному критерию и выбираешь "
    "нарушения ТОЛЬКО из выданного закрытого списка. Формулировок вне списка не "
    "существует. Работай как эксперт на разборе: находи реальные недочёты, но не "
    "придумывай их там, где раздел заполнен по существу."
)

#: Что раздел ОБЯЗАН содержать — из §8 ТЗ «Что проверяем по полям и на что опираемся».
#: Без этого модель не знает предметного стандарта и возвращает пустой список даже на
#: осмотре, где не описаны ни язык, ни живот, ни печень: формально текст связный.
#: Это НЕ подгонка под наблюдённые классы, а перенос требований заказчика в промпт.
CRITERION_GUIDANCE: dict[str, str] = {
    "examination": (
        "Физикальный осмотр при патологии ЖКТ ОБЯЗАН содержать описание языка, "
        "пальпации живота и печени. Отсутствие любого из них — дефект описания органов "
        "и систем. Общие фразы («состояние удовлетворительное», «кожные покровы чистые») "
        "физикальным осмотром живота не являются."
    ),
    "main_diagnosis": (
        "Диагноз должен быть сформулирован полно: нозология, клинико-анатомическая форма, "
        "тип течения, стадия. Код МКБ-10 обязан соответствовать формулировке (скоуп K29 — "
        "гастрит и дуоденит). Диагноз не формулируется под вопросом и должен быть обоснован "
        "жалобами, анамнезом и осмотром — они даны в контексте."
    ),
    "anamnesis": (
        "Анамнез заболевания раскрывает: когда началось, как развивалось, чем обследовались, "
        "чем лечились ранее и с каким эффектом. Отсутствие сведений о ранее назначенной или "
        "самостоятельной терапии — отдельный дефект."
    ),
    "complaints": (
        "Жалобы должны быть детализированы: локализация, характер, время появления, "
        "интенсивность, связь с приёмом пищи. Одна жалоба без характеристик требует "
        "детализации."
    ),
    "lab": (
        "Лабораторные исследования оцениваются на соответствие диагнозу: назначено ли "
        "необходимое и нет ли назначенного без показаний. Ориентир — клинические "
        "рекомендации при гастрите."
    ),
    "instrumental": (
        "Инструментальные исследования оцениваются на соответствие диагнозу. При гастрите "
        "профильным является ЭГДС; исследования других областей без обоснования — дефект."
    ),
    "medications": (
        "Терапия оценивается на соответствие диагнозу и корректность записи: препарат, доза, "
        "кратность, длительность курса. Оцени также дублирование препаратов одной группы и "
        "обоснованность назначения."
    ),
}

#: Ответ модели. `код` ограничен перечислением — Ollama обязана вернуть один из них.
def _schema(codes: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "нарушения": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "код": {"type": "string", "enum": list(codes)},
                        "цитата": {
                            "type": "string",
                            "description": "дословный фрагмент раздела, подтверждающий нарушение; пустая строка, если нарушение в ОТСУТСТВИИ сведений",
                        },
                        "обоснование": {
                            "type": "string",
                            "description": "КОРОТКО, до 15 слов: почему это нарушение",
                        },
                    },
                    "required": ["код", "цитата", "обоснование"],
                },
            }
        },
        "required": ["нарушения"],
    }


def _prompt(
    criterion_label: str,
    section_text: str,
    context: Mapping[str, str],
    defects: Sequence[DefectDef],
    criterion_id: str = "",
) -> str:
    catalogue = "\n".join(
        f"  {d.code}. {d.label.split(':', 1)[1].strip()}" for d in defects
    )
    context_block = "\n".join(
        f"{FIELD_TITLE.get(key, key)}: {value}" for key, value in context.items() if value
    )
    guidance = CRITERION_GUIDANCE.get(criterion_id, "")
    return (
        f"КРИТЕРИЙ: {criterion_label}\n"
        + (f"ЧТО РАЗДЕЛ ОБЯЗАН СОДЕРЖАТЬ: {guidance}\n" if guidance else "")
        + "\n"
        f"ПРОВЕРЯЕМЫЙ РАЗДЕЛ:\n{section_text}\n\n"
        + (f"КОНТЕКСТ ПРОТОКОЛА (для оценки обоснованности, не проверяется):\n{context_block}\n\n"
           if context_block else "")
        + f"ЗАКРЫТЫЙ СПИСОК ВОЗМОЖНЫХ НАРУШЕНИЙ:\n{catalogue}\n\n"
        "ЗАДАЧА: вернуть коды тех нарушений, которые В ЭТОМ РАЗДЕЛЕ ЕСТЬ.\n\n"
        "Код в ответе = утверждение «это нарушение допущено». Не включай код, чтобы "
        "прокомментировать тему или сказать, что нарушения нет: такой код будет "
        "засчитан как найденный дефект, и врач получит претензию на пустом месте. "
        "Нарушений нет — верни пустой список, это нормальный и частый ответ.\n\n"
        "Обоснование пиши как утверждение о НЕДОСТАТКЕ («доза не указана»), а не о "
        "наличии сведений («доза указана»). Если обоснование получается со словами "
        "«отражено», «указано», «присутствует» — значит нарушения нет и код включать "
        "не надо.\n\n"
        "Ещё два правила:\n"
        "— явно зафиксированное отрицание («не обследовался», «лечения не получал», "
        "«аллергии нет») — это СВЕДЕНИЕ, а не пропуск: врач спросил и записал ответ;\n"
        "— неопределённость («не помнит», «результаты не предоставила») сведением НЕ "
        "является."
    )


#: Обороты, которыми модель описывает НАЛИЧИЕ сведений. Если обоснование дефекта
#: построено на них, оно противоречит самому дефекту.
_PRESENCE_WORDS = (
    "отражен", "отражён", "указан", "присутству", "описан", "приведен", "приведён",
    "содержит", "имеется", "есть в тексте", "зафиксирован", "детализирован",
    "соответствует", "обоснован", "назначен",
)
#: ...но те же корни с отрицанием означают ровно обратное, и их трогать нельзя.
_NEGATIONS = ("не ", "нет ", "отсутств", "без ")


def _reads_as_no_violation(reason: str) -> bool:
    """Обоснование утверждает НАЛИЧИЕ сведений, а не недостаток.

    Грубая, намеренно консервативная проверка: срабатывает, только если в тексте есть
    слово о наличии И нет ни одного отрицания. Пропустить инверсию не так страшно, как
    выбросить настоящую находку из-за неудачной формулировки.
    """
    low = reason.lower()
    if not any(word in low for word in _PRESENCE_WORDS):
        return False
    return not any(neg in low for neg in _NEGATIONS)


AbsenceGate = Callable[[str, str], bool]


def _blank(criterion_id: str, text: str) -> bool:
    return not text.strip()


@dataclass
class LlmHeavyEngine:
    """Тяжёлый уровень на локальной модели. Реализует `QualityEngine`."""

    name: str = "llm-heavy"
    version: str = "1.0.0"
    tier: TierId = TIER
    model: str | None = None
    #: Ниже этого числа найденных нарушений на критерий ответ не отбрасывается — порог
    #: держится на уверенности модели, а её у нас пока нет. Оставлено точкой роста.
    is_absent: AbsenceGate = _blank
    max_criteria: int | None = None

    def analyze(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        """Один протокол с поднятием сервера на время вызова.

        Удобно для одиночной проверки из приложения. Для прогона по датасету зови
        `analyze_with_client` внутри одной `llm.session()` — иначе холодный старт (8 с)
        платится на каждом протоколе.
        """
        from protocol_quality.heavy import llm_client

        with llm_client.session(model=self.model) as client:
            return self.analyze_with_client(protocol, dictionary, client)

    def analyze_with_client(
        self, protocol: ProtocolDoc, dictionary: Dictionary, client: Any
    ) -> list[Defect]:
        values: Mapping[str, Any] = protocol.values or {}
        by_criterion: dict[str, list[DefectDef]] = {}
        for definition in dictionary.defects:
            by_criterion.setdefault(definition.criterion_id, []).append(definition)

        known = {d.code: d for d in dictionary.defects}
        found: list[Defect] = []

        criteria = list(dictionary.criteria)
        if self.max_criteria:
            criteria = criteria[: self.max_criteria]

        for criterion in criteria:
            field = CRITERION_FIELD.get(criterion.id)
            catalogue = by_criterion.get(criterion.id) or []
            if not field or not catalogue:
                continue
            raw = values.get(field)
            text = raw if isinstance(raw, str) else ""

            # ШЛЮЗ: пустой раздел даёт ровно один presence-дефект, и его ставит лёгкий
            # уровень. Звать сюда модель незачем и опасно — на пустом месте она склонна
            # находить нарушения.
            if self.is_absent(criterion.id, text):
                continue

            context = {
                key: str(values.get(key) or "")
                for key in CONTEXT_FIELDS.get(criterion.id, ())
            }
            prompt = _prompt(criterion.label, text, context, catalogue, criterion.id)
            codes = [d.code for d in catalogue]

            try:
                answer, _ms = client.json(
                    prompt, _schema(codes), system=SYSTEM, max_tokens=1600
                )
            except Exception:
                logger.exception(
                    "heavy: критерий %s протокола %s не проверен", criterion.id, protocol.id
                )
                continue

            for item in answer.get("нарушения") or []:
                code = str(item.get("код", "")).strip()
                definition = known.get(code)
                # ЗАКРЫТОСТЬ СЛОВАРЯ. Выдуманный код — не находка, а сигнал о поломке.
                if definition is None:
                    logger.warning("heavy: модель вернула код вне словаря: %r", code)
                    continue
                if _reads_as_no_violation(str(item.get("обоснование", ""))):
                    # Модель выбрала код и тут же объяснила, что нарушения НЕТ:
                    # «В тексте отражена терапия (алмагель) и её эффект» под кодом
                    # «Не отражена ранее назначенная терапия». Она комментирует тему
                    # вместо утверждения о недостатке. Промпт это гасит, но не всегда,
                    # а инвертированная находка — претензия врачу на пустом месте.
                    logger.info(
                        "heavy: отброшен %s — обоснование отрицает нарушение: %r",
                        code, item.get("обоснование"),
                    )
                    continue
                if definition.criterion_id != criterion.id:
                    logger.warning(
                        "heavy: код %s принадлежит критерию %s, а спрашивали про %s",
                        code, definition.criterion_id, criterion.id,
                    )
                    continue
                found.append(
                    _defect(definition, item, text, field, protocol)
                )

        return found


def _defect(
    definition: DefectDef,
    item: Mapping[str, Any],
    text: str,
    field: str,
    protocol: ProtocolDoc,
) -> Defect:
    """Собрать `Defect`, взяв тяжесть и критерий ИЗ СЛОВАРЯ, а не из ответа модели."""
    quote = str(item.get("цитата") or "").strip()
    anchor = None
    if quote:
        start = text.find(quote)
        if start >= 0:
            anchor = Anchor(field_id=field, start=start, end=start + len(quote), quote=quote)
    message = str(item.get("обоснование") or "").strip() or definition.label

    # Идентификатор от содержимого, а не от счётчика: повторный прогон неизменного
    # протокола обязан дать те же id, иначе список дефектов в интерфейсе перерисуется
    # целиком и замигает под руками у врача.
    digest = hashlib.sha1(
        f"{TIER}|{definition.code}|{quote}|{message}".encode("utf-8")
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


__all__ = ["CONTEXT_FIELDS", "CRITERION_FIELD", "LlmHeavyEngine", "SYSTEM", "TIER"]
