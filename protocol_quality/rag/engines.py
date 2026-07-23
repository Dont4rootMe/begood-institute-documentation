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

from protocol_quality.contracts import Defect, Dictionary, ProtocolDoc, TierId
from protocol_quality.heavy.llm_engine import LlmHeavyEngine
from protocol_quality.light import presence
from protocol_quality.light.checks import CHECK_REGISTRY
from protocol_quality.light.engine import StubLightEngine
from protocol_quality.rag.clinical_rag import ClinicalRagEngine
from protocol_quality.rag.cr_rules import CrRulesCheck
from protocol_quality.rag.grls_rag import GrlsRagEngine
from protocol_quality.rag.standard_rules import StandardRulesCheck


def _gate(criterion: str, text: str) -> bool:
    """Единый шлюз пустоты — тот же `presence`, что у master. Один владелец решения."""
    return presence.detect_absence(criterion, text).absent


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
            )
        )


class RagHeavyEngine:
    """LLM-выбор из словаря + RAG-модули 3–4. Тяжёлый уровень. Реализует `QualityEngine`."""

    name = "rag-heavy"
    version = "1.0.0"
    tier: TierId = "heavy"

    def __init__(self, model: str | None = None) -> None:
        self.model = model
        self._grls = GrlsRagEngine(is_absent=_gate)
        self._clinical = ClinicalRagEngine(is_absent=_gate, model=model)
        self._llm = LlmHeavyEngine(model=model, is_absent=_gate)

    def analyze(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        from protocol_quality.heavy import llm_client

        generative = self.model or llm_client.heavy_model()
        with llm_client.session(
            models=[llm_client.embed_model(), generative], model=generative
        ) as client:
            return self.analyze_with_client(protocol, dictionary, client)

    def analyze_with_client(
        self, protocol: ProtocolDoc, dictionary: Dictionary, client: Any
    ) -> list[Defect]:
        clinical = self._clinical.analyze_with_client(protocol, dictionary, client)
        grls = self._grls.analyze(protocol, dictionary)  # sparse-only, клиент не нужен
        owned = {d.code for d in clinical} | {d.code for d in grls}
        llm = [
            d
            for d in self._llm.analyze_with_client(protocol, dictionary, client)
            if d.code not in owned
        ]
        return [*clinical, *grls, *llm]


__all__ = ["LightPlusEngine", "RagHeavyEngine"]
