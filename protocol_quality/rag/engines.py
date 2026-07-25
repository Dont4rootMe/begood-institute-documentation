"""Композитные движки: master-детекторы + модули RAG-плана, за тем же `QualityEngine`.

Новые детекторы встают в общий реестр, но НЕ подменяют выверенные базовые движки
(`stub-light`, `llm-heavy`) — те остаются нетронутой опорной линией замера. Композиты
подключаются через `BEGOOD_LIGHT_ENGINE=light-plus` / `BEGOOD_HEAVY_ENGINE=rag-heavy`,
поэтому цифры базового датасета для базовых движков не сдвигаются молча.

## Лёгкий: `light-plus`

master-проверки (`CHECK_REGISTRY`) + модуль 1 (`standard_rules`) + модуль 2 (`cr_rules`).
Всё детерминированно, укладывается в бюджет «на каждое нажатие». Шлюз пустоты у всех один
— `presence`, поэтому пустой раздел по-прежнему даёт ровно один presence-дефект.

## Тяжёлый: `rag-heavy`

`LlmHeavyEngine` (выбор из закрытого словаря) + модуль 3 (`grls_rag`) + модуль 4
(`clinical_rag`). Одна `llm.session` на протокол — сервер и модели поднимаются один раз, а
не на каждый суб-движок.

**Разведение дублей.** `clinical_rag` (заземлённый, с цитатой) и `grls_rag` — ВЛАДЕЛЬЦЫ
своих кодов (D02/D10/D60, D13/D18/D17). Если `LlmHeavyEngine` вернёт тот же код на том же
протоколе, его находка отбрасывается: у RAG-версии есть обоснование-цитата, а два чипа на
один дефект — шум. Коды, которых RAG не касался, `LlmHeavyEngine` отдаёт как обычно.
"""

from __future__ import annotations

from typing import Any
from dataclasses import replace

from protocol_quality.contracts import Defect, Dictionary, ProtocolDoc, TierId
from protocol_quality.heavy.llm_engine import LlmHeavyEngine
from protocol_quality.light import presence
from protocol_quality.light.checks import CHECK_REGISTRY
from protocol_quality.light.engine import StubLightEngine
from protocol_quality.rag.clinical_rag import ClinicalRagEngine
from protocol_quality.rag.cr_rules import CrRulesCheck, SectionAbbrevCheck
from protocol_quality.rag.grls_rag import GrlsRagEngine
from protocol_quality.rag.standard_rules import StandardRulesCheck


def _gate(criterion: str, text: str) -> bool:
    """Единый шлюз пустоты — тот же `presence`, что у master. Один владелец решения."""
    return presence.detect_absence(criterion, text).absent


#: Коды, которые НАДЁЖНО ловят детерминированные детекторы light-plus — их НЕ отдаём
#: LLM: правило точнее, а модель на них дублирует и галлюцинирует (напр. заявляет
#: «не указан тип течения» на «хроническом… в стадии ремиссии»). Структура/кодировка
#: диагноза, сокращения, пустые разделы, перечень стандарта, опасные пары.
_DETERMINISTIC_CODES: frozenset[str] = frozenset({
    "D03", "D04", "D05", "D06",                              # diagnosis / cr_rules
    "D39", "D50", "D61",                                     # abbreviations
    "D09", "D11", "D34", "D41", "D48", "D53", "D58",         # presence (пустые разделы)
    "D52", "D54", "D57",                                     # standard_rules
    "D13", "D16", "D18",                                     # grls / эрадикация / педиатрия
})


class LightPlusEngine(StubLightEngine):
    """master-проверки + детерминированные модули 1–2. Лёгкий уровень."""

    name = "light-plus"
    version = "1.0.0"
    tier: TierId = "light"

    def __init__(self) -> None:
        super().__init__(
            checks=CHECK_REGISTRY
            + (
                StandardRulesCheck(is_absent=_gate),
                CrRulesCheck(is_absent=_gate),
                SectionAbbrevCheck(is_absent=_gate),
            )
        )


#: Коды, которыми ВЛАДЕЕТ light-core (переносимые детерминированные правила). Из вокабуляра
#: рулбука тяжёлого тира они исключаются, чтобы не было двух чипов на один дефект. D18 сюда
#: НЕ входит намеренно: детский возраст ловит правило, взрослое противопоказание — рулбук,
#: а дедуп по коду сливает совпадение.
LIGHT_CORE_CODES: frozenset[str] = frozenset({
    "D09", "D11", "D34", "D41", "D48", "D53", "D58",  # presence (пустые разделы)
    "D39", "D61", "D05", "D50",                        # сокращения (лексика)
    "D03", "D06",                                      # диагноз: МКБ-мап + под-вопросом
})


class LightCoreEngine(StubLightEngine):
    """Только переносимые детерминированные проверки: presence + сокращения + МКБ/под-вопросом
    + детский возраст. Всё «намайненное» на синтетику (наборы блоков лекарств, combo «не
    обоснован», онкомаркер-триггер, точные шаблоны) ушло в rulebook тяжёлого тира."""

    name = "light-core"
    version = "1.0.0"
    tier: TierId = "light"

    def __init__(self) -> None:
        from protocol_quality.light.age_contra import AgeContraindicationCheck
        from protocol_quality.light.checks import (
            AbbreviationsCheck,
            DiagnosisCheck,
            PresenceCheck,
        )

        super().__init__(checks=(
            PresenceCheck(),
            AbbreviationsCheck(),
            DiagnosisCheck(),
            SectionAbbrevCheck(is_absent=_gate),
            AgeContraindicationCheck(),
        ))


class RagHeavyEngine:
    """LLM-выбор из словаря + RAG-модули 3–4. Тяжёлый уровень. Реализует `QualityEngine`."""

    name = "rag-heavy"
    version = "1.0.0"
    tier: TierId = "heavy"

    def __init__(self, model: str | None = None) -> None:
        self.model = model
        self._grls = GrlsRagEngine(is_absent=_gate)
        self._clinical = ClinicalRagEngine(is_absent=_gate, model=model)
        self._llm = LlmHeavyEngine(
            model=model, is_absent=_gate, exclude_codes=_DETERMINISTIC_CODES
        )
        self._index: Any = None

    def _retriever(self, client: Any) -> Any:
        """Общий ретривер на запрос: индекс кешируется, клиент сессии — для эмбеддинга."""
        try:
            from protocol_quality.rag import index as index_mod
            from protocol_quality.rag.retrieve import Retriever

            if self._index is None:
                self._index = index_mod.load()
            return Retriever(self._index, client=client)
        except Exception:
            return None

    def analyze(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        from protocol_quality.heavy import llm_client

        generative = self.model or (
            llm_client.heavy_model() if llm_client.llm_provider() == "ollama" else None
        )
        with llm_client.session(
            models=[name for name in (llm_client.embed_model(), generative) if name],
            model=generative,
        ) as client:
            return self.analyze_with_client(protocol, dictionary, client)

    def analyze_with_client(
        self, protocol: ProtocolDoc, dictionary: Dictionary, client: Any
    ) -> list[Defect]:
        from protocol_quality.rag.scope import load_scope

        scope = load_scope(dictionary)
        scoped_dictionary = scope.scoped_dictionary(dictionary)
        clinical_engine = replace(self._clinical, scope=scope)
        clinical = clinical_engine.analyze_with_client(
            protocol, scoped_dictionary, client
        )
        # В train scope D13/D18 отсутствуют, поэтому не создаём даже sparse GRLS queries.
        grls = (
            self._grls.analyze(protocol, scoped_dictionary)
            if any(code in scope.codes for code in ("D13", "D18"))
            else []
        )
        owned = {d.code for d in clinical} | {d.code for d in grls}
        retriever = self._retriever(client)  # заземление КАЖДОГО критерия фрагментом КР
        llm = [
            d
            for d in self._llm.analyze_with_client(
                protocol, scoped_dictionary, client, retriever
            )
            if d.code not in owned
        ]
        return [*clinical, *grls, *llm]


__all__ = ["LIGHT_CORE_CODES", "LightCoreEngine", "LightPlusEngine", "RagHeavyEngine"]
