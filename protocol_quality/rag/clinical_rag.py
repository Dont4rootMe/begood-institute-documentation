"""Модуль 4 — `clinical_rag`. RAG по КР + LLM-СУДЬЯ с порогом и обязательной цитатой.

Дефекты, требующие клинического СУЖДЕНИЯ, а не сравнения множеств: обоснован ли диагноз,
детализированы ли жалобы. Здесь RAG оправдан — корпус КР большой и открытый, — но вердикт
выносит модель, поэтому это самый рискованный модуль (исследовательский).

## Три защиты от ложного обвинения (§10 ТЗ: оно дороже пропуска)

1. **Заземление на КР.** Модель судит не «из головы», а по НАЙДЕННОМУ фрагменту
   клинических рекомендаций (ретрив по нужной population). Фрагмент кладётся в промпт как
   основание и в дефект как ОБЯЗАТЕЛЬНАЯ цитата — без него дефект не выпускается.
2. **Высокий порог.** D02 (диагноз не обоснован, красный) выпускается ТОЛЬКО при
   уверенности «высокая». Это прямое исполнение предупреждения README: «в реальных картах
   гистология часто в другом визите → LLM будет штамповать ложные D02».
3. **Подача как ПОДОЗРЕНИЕ.** Каждый дефект помечен `data["suspicion"]=True` — это сигнал
   врачу «проверьте», а не «нарушение установлено». Финальное решение за человеком
   (§13 ТЗ, человек в контуре).

## Почему не жёсткое правило для D02/D10

Диагноз ХГ — морфологический, обоснован гистологией/эндоскопией и/или H. pylori. Но
гистология часто в другом документе. Жёсткое «нет гистологии в тексте → D02» дало бы
сплошной ложняк. Поэтому — судья с порогом, а не правило (README, «Границы»).
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from protocol_quality.anchors import make_anchor
from protocol_quality.contracts import Anchor, Defect, Dictionary, ProtocolDoc, TierId

logger = logging.getLogger(__name__)

TIER: TierId = "heavy"

FIELD_TITLE = {
    "complaints": "Жалобы",
    "anamnesis": "Анамнез текущего заболевания",
    "examination": "Осмотр",
    "main_diagnosis": "Основной диагноз",
    "icd10": "Код и наименование по МКБ-10",
    "age": "Возраст",
    "sex": "Пол",
}

SYSTEM = (
    "Ты — врач-эксперт по контролю качества медицинской документации. Ты оцениваешь "
    "раздел протокола, ОПИРАЯСЬ на приведённый фрагмент клинических рекомендаций, и "
    "выносишь осторожное суждение. Ложное обвинение дороже пропуска: сомневаешься — "
    "считай, что нарушения нет."
)

PresenceGate = Callable[[str, str], bool]


def _blank(criterion: str, text: str) -> bool:
    return not text.strip()


def _text(values: Mapping[str, Any], field_id: str) -> str:
    value = values.get(field_id)
    return value if isinstance(value, str) else ""


def _population(values: Mapping[str, Any]) -> str:
    """adults / children по возрасту — для фильтра ретрива по нужной КР."""
    import re

    age = _text(values, "age").lower()
    m = re.search(r"\d+", age)
    if m and (int(m.group()) < 18 or "мес" in age):
        return "children"
    return "adults"


@dataclass(frozen=True)
class Target:
    """Одна цель судьи: какой раздел судим, чем заземляем, что спрашиваем.

    `ok_category` — ответ «нарушения нет» (единственный на цель, без синонимов, чтобы
    модель не металась между «полностью»/«достаточно»). `verdicts` — категории-нарушения:
    (категория) → (код дефекта, минимальная уверенность для выпуска).
    """

    key: str
    section_field: str
    context_fields: tuple[str, ...]
    query: str
    guidance: str
    ok_category: str
    verdicts: dict[str, tuple[str, str]]
    question: str

    def categories(self) -> list[str]:
        return [self.ok_category, *self.verdicts]


#: «Обоснован» → нарушения нет. «Частично» → D10 (жёлт). «Не обоснован» → D02 (красн),
#: только при ВЫСОКОЙ уверенности (§10: ложное обвинение в необоснованном диагнозе дорого).
DIAGNOSIS = Target(
    key="diagnosis_justification",
    section_field="main_diagnosis",
    context_fields=("complaints", "anamnesis", "examination", "icd10"),
    query=("критерии установления диагноза гастрит дуоденит обоснование "
           "морфологический гистология биопсия helicobacter pylori"),
    guidance=("Диагноз гастрита/дуоденита — морфологический: обоснован гистологией или "
              "эндоскопией и/или тестом на H. pylori, а также согласуется с жалобами, "
              "анамнезом и осмотром."),
    question=("Обоснован ли основной диагноз данными протокола и критериями КР? "
              "«частично» — если поддержан не полностью; «не обоснован» — если данных "
              "жалоб/анамнеза/осмотра/исследований для него нет. Учти: гистология/тест "
              "могли быть отражены как назначение."),
    ok_category="обоснован",
    verdicts={"не обоснован": ("D02", "высокая"), "частично": ("D10", "средняя")},
)

COMPLAINTS = Target(
    key="complaints_detail",
    section_field="complaints",
    context_fields=("main_diagnosis",),
    query=("детализация жалоб диспепсия локализация характер боли связь с приёмом пищи "
           "интенсивность длительность"),
    guidance=("Жалобы при гастрите детализируются по элементам: локализация, характер, "
              "время появления, интенсивность, связь с приёмом пищи, длительность. Одна "
              "жалоба без этих характеристик (например, просто «боли в животе») — скудно."),
    question=("Детализированы ли жалобы по элементам из ориентира, или описание СКУДНОЕ "
              "(жалоба названа без характеристик)?"),
    ok_category="детализированы",
    verdicts={"скудно": ("D60", "средняя")},
)

DEFAULT_TARGETS: tuple[Target, ...] = (DIAGNOSIS, COMPLAINTS)

#: Порядок уверенности для сравнения с порогом.
_CONF_RANK = {"низкая": 0, "средняя": 1, "высокая": 2}


def _schema(categories: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "оценка": {"type": "string", "enum": list(categories)},
            "уверенность": {"type": "string", "enum": ["низкая", "средняя", "высокая"]},
            "цитата_протокола": {
                "type": "string",
                "description": "дословный фрагмент раздела, к которому относится замечание; пустая строка, если замечание об ОТСУТСТВИИ сведений",
            },
        },
        "required": ["оценка", "уверенность", "цитата_протокола"],
    }


def _prompt(target: Target, section_text: str, context: Mapping[str, str], kr: str) -> str:
    categories = ", ".join(target.categories())
    # УНИВЕРСАЛЬНО: ЛЮБОЕ пустое поле контекста показываем явно «отсутствует» (не только
    # анамнез) — для оценки обоснованности важно, что поле НЕ заполнено.
    context_block = "\n".join(
        f"{FIELD_TITLE.get(k, k)}: {v.strip() if v.strip() else 'отсутствует'}"
        for k, v in context.items()
    )
    return (
        f"ФРАГМЕНТ КЛИНИЧЕСКИХ РЕКОМЕНДАЦИЙ (основание оценки):\n{kr}\n\n"
        f"ОРИЕНТИР: {target.guidance}\n\n"
        f"РАЗДЕЛ ПРОТОКОЛА «{FIELD_TITLE.get(target.section_field, target.section_field)}»:\n"
        f"{section_text}\n\n"
        + (f"КОНТЕКСТ ПРОТОКОЛА:\n{context_block}\n\n" if context_block else "")
        + f"ВОПРОС: {target.question}\n"
        f"Категории оценки: {categories}. Верни «оценку», «уверенность» и цитату из "
        f"раздела. Нарушение засчитывается только при ЯВНОМ несоответствии фрагменту КР; "
        f"сомневаешься — выбирай вариант «нарушения нет»."
    )


@dataclass
class ClinicalRagEngine:
    """RAG по КР + LLM-судья. Реализует `QualityEngine` (тяжёлый уровень)."""

    name: str = "clinical-rag"
    version: str = "1.0.0"
    tier: TierId = TIER
    model: str | None = None
    targets: tuple[Target, ...] = DEFAULT_TARGETS
    is_absent: PresenceGate = _blank
    _retriever: Any = field(default=None, repr=False)
    scope: Any = field(default=None, repr=False)

    def analyze(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        """Одиночный протокол с поднятием сервера. Нужны обе модели: эмбеддер и генеративная."""
        from protocol_quality.heavy import llm_client

        generative = self.model or (
            llm_client.heavy_model() if llm_client.llm_provider() == "ollama" else None
        )
        # Обе модели докачиваются, но КЛИЕНТ генерирует ГЕНЕРАТИВНОЙ (`model=`), а
        # `client.embed` внутри ретрива сам берёт эмбеддер — иначе судья уходит в bge-m3,
        # которая generate не поддерживает (Ollama отвечает 400).
        with llm_client.session(
            models=[name for name in (llm_client.embed_model(), generative) if name],
            model=generative,
        ) as client:
            return self.analyze_with_client(protocol, dictionary, client)

    def _ensure_retriever(self, client: Any) -> Any | None:
        if self._retriever is not None:
            return self._retriever
        try:
            from protocol_quality.rag import index as index_mod
            from protocol_quality.rag.retrieve import Retriever

            self._retriever = Retriever(index_mod.load(), client=client)
        except Exception:
            logger.warning("clinical-rag: индекс недоступен, детект пропущен", exc_info=True)
            self._retriever = None
        return self._retriever

    def analyze_with_client(
        self, protocol: ProtocolDoc, dictionary: Dictionary, client: Any
    ) -> list[Defect]:
        values: Mapping[str, Any] = protocol.values or {}
        retriever = self._ensure_retriever(client)
        if retriever is None:
            return []
        population = _population(values)

        defects: list[Defect] = []
        for target in self.targets:
            section_text = _text(values, target.section_field)
            if self.is_absent(target.section_field, section_text):
                continue  # пустой раздел — presence владеет им, судью не зовём
            defect = self._judge(target, values, section_text, retriever, population, client, dictionary)
            if defect is not None:
                defects.append(defect)
        return defects

    def _judge(
        self, target: Target, values: Mapping[str, Any], section_text: str,
        retriever: Any, population: str, client: Any, dictionary: Dictionary,
    ) -> Defect | None:
        active_code = next(
            (
                code
                for _category, (code, _confidence) in target.verdicts.items()
                if self.scope is None or self.scope.contains(code)
            ),
            None,
        )
        if active_code is None:
            return None

        if self.scope is not None:
            from protocol_quality.rag.query_planner import QueryPlanner

            bundle = QueryPlanner(self.scope).plan(
                active_code,
                values=values,
                clinical_query=target.query,
                keyword_query=target.query,
            )
            if bundle.status != "ready":
                return None
            hits = retriever.retrieve(
                bundle.clinical_query,
                doc_types=bundle.filters.doc_types,
                population=bundle.filters.population,
                section_kind=bundle.filters.section_kinds or None,
                chunk_types=bundle.expected_chunk_types or None,
                expected_chunk_types=bundle.expected_chunk_types,
                defect_scope=bundle.defect_scope,
                defect_code=active_code,
                k=8,
            )
        else:
            hits = retriever.retrieve(target.query, doc_type="кр", population=population, k=3)
        if not hits:
            return None  # нечем заземлить — не судим
        from protocol_quality.rag.evidence import pack_evidence

        pack = pack_evidence(
            active_code,
            self.scope.name if self.scope is not None else "legacy",
            hits,
        )
        kr = pack.render()
        context = {k: _text(values, k) for k in target.context_fields}

        if self.scope is not None:
            from protocol_quality.rag.semantic_judge import judge_candidate

            try:
                decision = judge_candidate(
                    client,
                    code=active_code,
                    section_text=section_text,
                    context=context,
                    guidance=target.guidance,
                    question=target.question,
                    pack=pack,
                )
            except Exception:
                logger.exception("clinical-rag: semantic judge %s не отработал", target.key)
                return None
            if decision is None:
                return None
            anchor = make_anchor(
                values, target.section_field, decision.protocol_quote
            )
            return self._finding(
                dictionary,
                decision.code,
                values,
                target,
                kr,
                decision.confidence,
                anchor=anchor,
                evidence_ids=decision.evidence_ids,
            )

        prompt = _prompt(target, section_text, context, kr)

        try:
            answer, _ms = client.json(
                prompt, _schema(target.categories()), system=SYSTEM, max_tokens=400
            )
        except Exception:
            logger.exception("clinical-rag: судья %s не отработал", target.key)
            return None

        verdict = target.verdicts.get(str(answer.get("оценка", "")).strip())
        if verdict is None:
            return None  # «полностью/достаточно» — нарушения нет
        code, min_conf = verdict
        if self.scope is not None and not self.scope.contains(code):
            return None
        conf = str(answer.get("уверенность", "низкая")).strip()
        if _CONF_RANK.get(conf, 0) < _CONF_RANK.get(min_conf, 2):
            return None  # ниже порога — не выпускаем (§10)

        quote = str(answer.get("цитата_протокола") or "").strip()
        if self.scope is not None and not quote:
            return None
        anchor = make_anchor(values, target.section_field, quote) if quote else None
        return self._finding(
            dictionary, code, values, target, kr, conf,
            anchor=anchor, evidence_ids=pack.evidence_ids,
        )

    def _finding(
        self, dictionary: Dictionary, code: str, values: Mapping[str, Any],
        target: Target, kr: str, conf: str, *, anchor: Anchor | None,
        evidence_ids: Sequence[str] = (),
    ) -> Defect:
        definition = next((d for d in dictionary.defects if d.code == code), None)
        if definition is None:
            raise KeyError(f"Код дефекта «{code}» отсутствует в словаре")
        message = (
            f"Подозрение ({conf} уверенность): {definition.label.split(':', 1)[-1].strip()}. "
            f"Требует проверки врачом; основание — клинические рекомендации."
        )
        digest = hashlib.sha1(
            f"{TIER}|{code}|{target.key}|{kr[:64]}".encode("utf-8")
        ).hexdigest()[:8]
        return Defect(
            id=f"h-{code.lower()}-{digest}",
            code=code,
            criterion_id=definition.criterion_id,
            severity=definition.severity,
            tier=TIER,
            message=message,
            anchor=anchor,
            data={"suspicion": True, "confidence": conf, "citation_kr": kr[:500],
                  "target": target.key, "evidence_ids": list(evidence_ids),
                  "needs_human_review": True},
        )


__all__ = ["ClinicalRagEngine", "DIAGNOSIS", "COMPLAINTS", "Target"]
