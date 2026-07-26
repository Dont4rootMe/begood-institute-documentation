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

`qwen3.5:35b` локально через Ollama, M1 Max: 1.35 с на короткий ответ, 3.8 с на
структурированный. `think=False` обязателен — модель рассуждающая, и без этого весь
бюджет токенов уходит в размышление, а видимый ответ приходит пустым.
`temperature=0` — вывод идёт эксперту, один протокол обязан давать один вердикт.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

from protocol_quality.contracts import (
    Anchor,
    Defect,
    Dictionary,
    DefectDef,
    ProtocolDoc,
    TierId,
)
from protocol_quality.heavy.rulebook import RULEBOOK, RuleEntry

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

#: Запрос к КР для заземления каждого критерия. Формулировка широкая — ретрив сам
#: подберёт релевантный фрагмент нужной population. В КР есть материал по всем разделам:
#: 2.1 жалобы/анамнез, 2.2 физикальное обследование, 2.3 лаб, 2.4 инстр, 3. лечение.
CRITERION_QUERY: dict[str, str] = {
    "complaints": "жалобы при гастрите диспепсия боль в эпигастрии детализация симптомов",
    "anamnesis": "анамнез заболевания гастрит ранее проведённое лечение эрадикация ЭГДС",
    "examination": "физикальное обследование осмотр пальпация живота язык при гастрите",
    "main_diagnosis": ("критерии установления диагноза гастрит дуоденит морфологический "
                       "гистология кодирование МКБ K29 рубрификация форма стадия"),
    "lab": "лабораторные исследования при гастрите общий анализ крови тест H. pylori",
    "instrumental": "инструментальные исследования ЭГДС эндоскопия биопсия желудка гастрит",
    "medications": ("лечение гастрита эрадикация H. pylori схема ингибитор протонной помпы "
                    "антибактериальные препараты доза длительность курса"),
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


def _or_absent(value: str) -> str:
    """Значение поля, либо «отсутствует» для пустого. Универсально для ЛЮБОГО поля."""
    return value.strip() if value.strip() else "отсутствует"


def _prompt(
    criterion_label: str,
    section_text: str,
    context: Mapping[str, str],
    defects: Sequence[DefectDef],
    criterion_id: str = "",
    kr_fragment: str = "",
) -> str:
    catalogue = "\n".join(
        f"  {d.code}. {d.label.split(':', 1)[1].strip()}" for d in defects
    )
    # УНИВЕРСАЛЬНОЕ правило: ЛЮБОЕ пустое поле показываем модели явно как «отсутствует», а
    # не прячем. Это касается ВСЕХ полей контекста (не только анамнеза): для оценки
    # обоснованности важно, что поле НЕ заполнено, а не просто «нет в промпте».
    context_block = "\n".join(
        f"{FIELD_TITLE.get(key, key)}: {_or_absent(value)}"
        for key, value in context.items()
    )
    guidance = CRITERION_GUIDANCE.get(criterion_id, "")

    # ВАЖНО: код МКБ-10 в промпт LLM СПЕЦИАЛЬНО не выносится в проверяемый раздел.
    # Корректность кодировки (D03) и форма/течение (D04) — ДЕТЕРМИНИРОВАННЫЕ правила
    # (`diagnosis.py`, `cr_rules`), они и владеют полем `icd10`. Класть код в промпт,
    # когда LLM эти коды не проверяет, — та самая непоследовательность (см.
    # docs/defect_detection_audit.md). Код остаётся лишь в КОНТЕКСТЕ для судительных кодов.
    section = section_text

    return (
        f"КРИТЕРИЙ: {criterion_label}\n"
        + (f"ЧТО РАЗДЕЛ ОБЯЗАН СОДЕРЖАТЬ: {guidance}\n" if guidance else "")
        + (f"\nФРАГМЕНТ КЛИНИЧЕСКИХ РЕКОМЕНДАЦИЙ (основание для оценки, не проверяется):\n{kr_fragment}\n"
           if kr_fragment.strip() else "")
        + "\n"
        f"ПРОВЕРЯЕМЫЙ РАЗДЕЛ:\n{section}\n\n"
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
    #: Коды, которые НЕ отдаём модели: их надёжно (и точнее) ловят детерминированные
    #: детекторы лёгкого уровня (кодировка МКБ, форма/течение диагноза, сокращения…).
    #: Модель на них ошибается и дублирует правило — композит передаёт сюда этот набор.
    exclude_codes: frozenset[str] = frozenset()
    #: Ретривер для заземления КАЖДОГО критерия фрагментом КР. Инжектится композитом
    #: (чтобы не тянуть зависимость heavy→rag на уровне модуля). None — без заземления.
    retriever: Any = None

    def analyze(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        """Один протокол с поднятием сервера на время вызова.

        Удобно для одиночной проверки из приложения. Для прогона по датасету зови
        `analyze_with_client` внутри одной `llm.session()` — иначе холодный старт (8 с)
        платится на каждом протоколе.
        """
        from protocol_quality.heavy import llm_client

        with llm_client.session(model=self.model) as client:
            return self.analyze_with_client(protocol, dictionary, client)

    def _ground(self, criterion_id: str, values: Mapping[str, Any]) -> str:
        """Фрагмент КР для заземления критерия. Пусто, если ретривера нет или он упал."""
        if self.retriever is None:
            return ""
        query = CRITERION_QUERY.get(criterion_id)
        if not query:
            return ""
        age = str(values.get("age") or "").lower()
        import re as _re

        m = _re.search(r"\d+", age)
        population = "children" if (m and int(m.group()) < 18) or "мес" in age else "adults"
        try:
            hits = self.retriever.retrieve(query, doc_type="кр", population=population, k=2)
        except Exception:
            logger.warning("heavy: заземление критерия %s не удалось", criterion_id, exc_info=True)
            return ""
        return "\n---\n".join(h.chunk.text for h in hits)

    def analyze_with_client(
        self, protocol: ProtocolDoc, dictionary: Dictionary, client: Any,
        retriever: Any = None,
    ) -> list[Defect]:
        # Ретривер приходит от композита на КАЖДЫЙ запрос (он завязан на клиента сессии),
        # поэтому глобальное состояние не трогаем — переопределяем на время вызова.
        if retriever is not None:
            self = replace(self, retriever=retriever)
        values: Mapping[str, Any] = protocol.values or {}
        by_criterion: dict[str, list[DefectDef]] = {}
        for definition in dictionary.defects:
            by_criterion.setdefault(definition.criterion_id, []).append(definition)

        known = {d.code: d for d in dictionary.defects}
        found: list[Defect] = []
        #: Один код — одна находка (эталон трактует дефекты как МНОЖЕСТВО). Модель иногда
        #: возвращает один код дважды с разными обоснованиями — второе отбрасываем.
        seen_codes: set[str] = set()

        criteria = list(dictionary.criteria)
        if self.max_criteria:
            criteria = criteria[: self.max_criteria]

        for criterion in criteria:
            field = CRITERION_FIELD.get(criterion.id)
            catalogue = by_criterion.get(criterion.id) or []
            # Отдаём модели только те формулировки, которых НЕ закрывает детерминированный
            # детектор: остальное правило ловит точнее, а модель на нём галлюцинирует.
            catalogue = [d for d in catalogue if d.code not in self.exclude_codes]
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
            kr_fragment = self._ground(criterion.id, values)
            prompt = _prompt(
                criterion.label, text, context, catalogue, criterion.id,
                kr_fragment=kr_fragment,
            )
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
                if code in seen_codes:
                    continue  # тот же код второй раз — дубликат, не второй дефект
                seen_codes.add(code)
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


#: Коды, надёжно закрытые ДЕТЕРМИНИРОВАННЫМИ детекторами лёгкого уровня (light-plus).
#: Модели их не отдаём: правило точнее, а генеративный выбор дублирует и галлюцинирует.
#: Отдельно от completeness-кодов — те принадлежат `CompletenessLlmCheck`, тоже LLM.
LIGHT_DETERMINISTIC_CODES: frozenset[str] = frozenset({
    "D03", "D04", "D05", "D06",                              # диагноз / кодировка / форма
    "D39", "D50", "D61",                                     # сокращения
    "D09", "D11", "D34", "D41", "D48", "D53", "D58",         # пустые разделы (presence)
    "D14", "D15", "D24", "D29", "D31", "DS01", "DS02",       # медикаменты
    "D52", "D54", "D57",                                     # перечень стандарта (модуль 1)
})


@dataclass
class LlmHeavyPlusEngine:
    """Тяжёлый уровень БЕЗ RAG: генеративный выбор из словаря + LLM-сверка полноты.

    Это RAG-free тяжёлый движок MVP. RAG (`rag-heavy`) допиливается на отдельной ветке и
    сюда не входит — ни ретривера, ни заземления, ни модулей `grls_rag`/`clinical_rag`.

    Состав:
      * `CompletenessLlmCheck` — семантическая полнота (D36/D42/D46/D60), extract-then-rule,
        выигравшая на независимых бенчмарках. ВЛАДЕЕТ своими кодами.
      * `LlmHeavyEngine` — выбор остальных дефектов критерия из закрытого словаря; из его
        вокабуляра исключены и детерминированные light-коды, и completeness-коды выше,
        чтобы не было двух чипов на один дефект.

    Одна `llm.session` на протокол: сервер и модель поднимаются один раз. Эмбеддер не
    нужен (RAG нет) — сессия грузит только генеративную модель.
    """

    name: str = "llm-heavy-plus"
    version: str = "1.0.0"
    tier: TierId = TIER
    model: str | None = None

    def __post_init__(self) -> None:
        from protocol_quality.heavy.completeness_llm import (
            OWNED_CODES,
            CompletenessLlmCheck,
        )

        self._completeness = CompletenessLlmCheck(is_absent=_presence_gate)
        self._llm = LlmHeavyEngine(
            model=self.model,
            is_absent=_presence_gate,
            exclude_codes=LIGHT_DETERMINISTIC_CODES | OWNED_CODES,
        )

    def analyze(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        from protocol_quality.heavy import llm_client

        with llm_client.session(model=self.model) as client:
            return self.analyze_with_client(protocol, dictionary, client)

    def analyze_with_client(
        self, protocol: ProtocolDoc, dictionary: Dictionary, client: Any
    ) -> list[Defect]:
        completeness = self._completeness.analyze_with_client(protocol, dictionary, client)
        owned = {d.code for d in completeness}
        # Ретривер не передаём — заземления/RAG нет. exclude_codes уже гарантирует, что
        # generic-проход не тронет completeness-коды, но подстрахуемся и здесь.
        generic = [
            d
            for d in self._llm.analyze_with_client(protocol, dictionary, client)
            if d.code not in owned
        ]
        return [*completeness, *generic]


def _presence_gate(criterion: str, text: str) -> bool:
    """Единый шлюз пустоты — тот же `presence`, что у лёгкого уровня. Один владелец."""
    from protocol_quality.light import presence

    return presence.detect_absence(criterion, text).absent


# --- Рулбук-движок: NL-критерии в промпте вместо хардкод-правил ----------------

def _schema_conf(codes: Sequence[str]) -> dict[str, Any]:
    """Как `_schema`, но с обязательным полем `уверенность` — порог отсечки в коде."""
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
                            "description": "дословный фрагмент раздела; пустая строка, если нарушение в ОТСУТСТВИИ сведений",
                        },
                        "обоснование": {
                            "type": "string",
                            "description": "КОРОТКО, до 15 слов: в чём НЕДОСТАТОК",
                        },
                        "уверенность": {
                            "type": "number",
                            "description": "0..1 — насколько уверенно нарушение есть",
                        },
                    },
                    "required": ["код", "цитата", "обоснование", "уверенность"],
                },
            }
        },
        "required": ["нарушения"],
    }


def _rulebook_prompt(
    criterion_label: str,
    section_text: str,
    context: Mapping[str, str],
    entries: Sequence[RuleEntry],
    criterion_id: str = "",
) -> str:
    """Промпт критерия: закрытый список кодов, У КАЖДОГО — свой NL-критерий решения."""
    lines = []
    for entry in entries:
        suffix = (
            "  [СУЖДЕНИЕ — код ставить как ПОДОЗРЕНИЕ только при явных основаниях]"
            if entry.judgment else ""
        )
        lines.append(f"  {entry.code}. {entry.nl}{suffix}")
    catalogue = "\n".join(lines)
    context_block = "\n".join(
        f"{FIELD_TITLE.get(key, key)}: {_or_absent(value)}"
        for key, value in context.items()
    )
    return (
        f"КРИТЕРИЙ: {criterion_label}\n\n"
        f"ПРОВЕРЯЕМЫЙ РАЗДЕЛ:\n{section_text}\n\n"
        + (
            f"КОНТЕКСТ ПРОТОКОЛА (для оценки обоснованности, не проверяется):\n{context_block}\n\n"
            if context_block else ""
        )
        + f"ЗАКРЫТЫЙ СПИСОК ВОЗМОЖНЫХ НАРУШЕНИЙ (код — когда ставить):\n{catalogue}\n\n"
        + "ЗАДАЧА: верни коды тех нарушений, которые В ЭТОМ РАЗДЕЛЕ ДЕЙСТВИТЕЛЬНО ЕСТЬ, "
        "с дословной цитатой, кратким обоснованием НЕДОСТАТКА и уверенностью 0..1. "
        "Нарушений нет — верни пустой список, это нормальный ответ. Обоснование пиши как "
        "утверждение о недостатке («доза не указана»), а не о наличии сведений. Для пунктов "
        "с пометкой [СУЖДЕНИЕ] ставь код только при явных основаниях: ложное обвинение "
        "дороже пропуска."
    )


@dataclass
class LlmHeavyRulebookEngine:
    """Тяжёлый уровень на NL-рулбуке. Реализует `QualityEngine`.

    Детекция всех несводимых к переносимому правилу дефектов управляется рулбуком
    (`protocol_quality.heavy.rulebook`), инжектируемым в промпт критерия. Хардкод-правил
    под синтетику здесь нет. Порог уверенности — в коде (тюнится без повторного прогона);
    судительные коды берут повышенный порог.
    """

    name: str = "llm-heavy-rulebook"
    version: str = "1.0.0"
    tier: TierId = TIER
    model: str | None = None
    conf_threshold: float = 0.5
    judgment_threshold: float = 0.7

    def analyze(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        from protocol_quality.heavy import llm_client

        with llm_client.session(model=self.model) as client:
            return self.analyze_with_client(protocol, dictionary, client)

    def analyze_with_client(
        self, protocol: ProtocolDoc, dictionary: Dictionary, client: Any
    ) -> list[Defect]:
        values: Mapping[str, Any] = protocol.values or {}
        known = {d.code: d for d in dictionary.defects}
        found: list[Defect] = []
        seen_codes: set[str] = set()

        for criterion in dictionary.criteria:
            entries = RULEBOOK.get(criterion.id, ())
            field = CRITERION_FIELD.get(criterion.id)
            if not entries or not field:
                continue
            raw = values.get(field)
            text = raw if isinstance(raw, str) else ""
            # Пустой раздел — ровно один presence-дефект лёгкого уровня. LLM не зовём.
            if _presence_gate(criterion.id, text):
                continue

            by_code_entry = {e.code: e for e in entries}
            context = {
                key: str(values.get(key) or "")
                for key in CONTEXT_FIELDS.get(criterion.id, ())
            }
            prompt = _rulebook_prompt(criterion.label, text, context, entries, criterion.id)
            codes = [e.code for e in entries]

            try:
                answer, _ms = client.json(
                    prompt, _schema_conf(codes), system=SYSTEM, max_tokens=1600
                )
            except Exception:
                logger.exception(
                    "rulebook: критерий %s протокола %s не проверен",
                    criterion.id, protocol.id,
                )
                continue

            for item in answer.get("нарушения") or []:
                code = str(item.get("код", "")).strip()
                definition = known.get(code)
                entry = by_code_entry.get(code)
                # Закрытость словаря И принадлежность коду ИМЕННО этого критерия.
                if definition is None or entry is None:
                    logger.warning("rulebook: код вне критерия/словаря: %r", code)
                    continue
                try:
                    confidence = float(item.get("уверенность"))
                except (TypeError, ValueError):
                    confidence = 0.0
                threshold = self.judgment_threshold if entry.judgment else self.conf_threshold
                if confidence < threshold:
                    continue
                if _reads_as_no_violation(str(item.get("обоснование", ""))):
                    continue
                if code in seen_codes:
                    continue
                seen_codes.add(code)
                found.append(_defect(definition, item, text, field, protocol))

        return found


__all__ = [
    "CONTEXT_FIELDS",
    "CRITERION_FIELD",
    "LIGHT_DETERMINISTIC_CODES",
    "LlmHeavyEngine",
    "LlmHeavyPlusEngine",
    "LlmHeavyRulebookEngine",
    "SYSTEM",
    "TIER",
]
