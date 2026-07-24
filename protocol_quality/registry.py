"""Engine selection and tier execution — the seam between the app and the analysis.

Two jobs:

  1. Decide WHICH engine runs for a tier, from `BEGOOD_LIGHT_ENGINE` /
     `BEGOOD_HEAVY_ENGINE`. Both are read through reader FUNCTIONS, never module
     constants: a constant is frozen at import time, which makes the value depend on
     import order and makes a test that sets the variable silently ineffective.
  2. Run that engine safely. `run_tier` never raises for an engine that misbehaves. A
     crashing heavy tier yields `TierInfo(status="error")` and an EMPTY defect list, and
     the request still returns the light tier's findings — losing one tier is a
     degraded report, losing the request is a broken product.

`run_tier` is also the boundary that makes the CLOSED DICTIONARY structurally true. It
conforms every defect an engine returns against the dictionary definition for its code:
unknown codes are dropped, and `criterion_id`/`severity` are overwritten from the
definition so one code always weighs the same no matter which engine reported it. An
engine cannot invent a code, cannot re-weight one, and cannot produce a defect that
scoring would fail to attribute to a criterion.

Finally, `run_tier` computes the `content_hash` recorded in the tier's provenance. The
two tiers run at different moments, so parts of a report have different ages; comparing
a tier's recorded hash to the protocol's current hash is what yields fresh|stale, and it
is what stops a defect chip from claiming a problem the user already fixed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import replace
from datetime import datetime
from typing import Any, Iterable, Mapping

from protocol_quality.contracts import (
    Defect,
    Dictionary,
    ProtocolDoc,
    QualityEngine,
    TierId,
    TierInfo,
)
from protocol_quality.heavy.engine import StubHeavyEngine
from protocol_quality.heavy.llm_engine import (
    LlmHeavyEngine,
    LlmHeavyPlusEngine,
    LlmHeavyRulebookEngine,
)
from protocol_quality.light.engine import StubLightEngine
from protocol_quality.rag.engines import LightCoreEngine, LightPlusEngine, RagHeavyEngine

logger = logging.getLogger(__name__)

DEFAULT_LIGHT_ENGINE = "stub-light"
DEFAULT_HEAVY_ENGINE = "stub-heavy"

#: Every engine the process can run, by name.
#:
#: A new engine — the AI team's real light NLP, the real LLM heavy tier — is added by
#: registering an instance here and pointing the matching environment variable at it.
#: Nothing else in the system needs to change: the web layer asks this module for an
#: engine and gets whatever is configured.
#:
#: `light-plus` и `rag-heavy` — композиты RAG-плана (master + модули 1–4). Они ДОБАВЛЕНЫ,
#: а базовые `stub-light`/`llm-heavy` оставлены как есть: базовая линия замера не должна
#: сдвигаться от подключения новых детекторов. Выбор — через `BEGOOD_*_ENGINE`.
#:
#: `llm-heavy-plus` — тяжёлый тир MVP БЕЗ RAG: generic-выбор из словаря + LLM-сверка
#: полноты (`CompletenessLlmCheck`). RAG (`rag-heavy`) допиливается на отдельной ветке и
#: в продуктовый heavy сейчас не входит.
ENGINE_REGISTRY: dict[str, QualityEngine] = {
    engine.name: engine
    for engine in (
        StubLightEngine(),
        StubHeavyEngine(),
        LlmHeavyEngine(),
        LlmHeavyPlusEngine(),
        LlmHeavyRulebookEngine(),
        LightPlusEngine(),
        LightCoreEngine(),
        RagHeavyEngine(),
    )
}


class EngineNotFound(LookupError):
    """`BEGOOD_LIGHT_ENGINE` / `BEGOOD_HEAVY_ENGINE` names an engine that is not
    registered, or one registered for the other tier."""


def light_engine_name() -> str:
    """Configured light-tier engine name. Read at call time, not at import."""
    return os.environ.get("BEGOOD_LIGHT_ENGINE", "").strip() or DEFAULT_LIGHT_ENGINE


def heavy_engine_name() -> str:
    """Configured heavy-tier engine name. Read at call time, not at import."""
    return os.environ.get("BEGOOD_HEAVY_ENGINE", "").strip() or DEFAULT_HEAVY_ENGINE


def engine_name(tier: TierId) -> str:
    """Configured engine name for either tier."""
    return light_engine_name() if tier == "light" else heavy_engine_name()


def resolve_engine(tier: TierId, override: str | None = None) -> QualityEngine:
    """The engine instance configured for `tier`.

    A bare family name is accepted as shorthand for its per-tier member, so
    `BEGOOD_LIGHT_ENGINE=stub` and `BEGOOD_HEAVY_ENGINE=stub` select `stub-light` and
    `stub-heavy` respectively. That keeps a deployment from having to name the same
    family twice with two different suffixes just to say "use the stubs".

    `override` selects an engine for THIS call only (e.g. the site's «реальное решение»
    toggle), bypassing the env default without mutating global state — a per-request
    choice must not leak into concurrent requests.

    Raises `EngineNotFound` for an unknown name or a tier mismatch — running a light
    engine in the heavy slot would silently make the expensive tier report nothing new,
    which is far worse than refusing.
    """
    configured = override or engine_name(tier)

    engine = ENGINE_REGISTRY.get(configured) or ENGINE_REGISTRY.get(f"{configured}-{tier}")
    if engine is None:
        raise EngineNotFound(
            f"Движок «{configured}» для уровня «{tier}» не зарегистрирован; "
            f"доступны: {sorted(ENGINE_REGISTRY)}"
        )

    if engine.tier != tier:
        raise EngineNotFound(
            f"Движок «{engine.name}» относится к уровню «{engine.tier}», "
            f"а запрошен уровень «{tier}»"
        )

    return engine


def content_hash(values: Mapping[str, Any]) -> str:
    """Stable hash of a protocol's values — the identity of "the text as it stands".

    Canonicalised with sorted keys and no insignificant whitespace, so the hash depends
    on CONTENT and not on dict ordering or JSON formatting. Byte-for-byte the same
    canonicalisation as `webapp.store.content_hash`; the two must never disagree about
    what "the same text" means, because comparing hashes from different functions can
    only ever yield "different" and every tier would read as permanently stale.

    Deliberately duplicated rather than imported: `protocol_quality` knows nothing about
    the web layer, and inverting that dependency to save six lines would be a bad trade.
    """
    canonical = json.dumps(values, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def conform_defects(
    defects: Iterable[Defect], dictionary: Dictionary, tier: TierId
) -> list[Defect]:
    """Force an engine's output to obey the closed vocabulary.

    Drops findings whose `code` is not in the dictionary — with a warning, because an
    engine emitting an unknown code is a real bug and must not merely vanish — and
    rewrites `criterion_id`, `severity` and `tier` from the dictionary definition so the
    report cannot contain a defect that scoring is unable to attribute.

    Duplicate ids collapse to the first occurrence: engine ids are content-derived, so
    two identical findings are one finding reported twice.
    """
    definitions = {d.code: d for d in dictionary.defects}
    conformed: list[Defect] = []
    seen: set[str] = set()

    for defect in defects:
        definition = definitions.get(defect.code)
        if definition is None:
            logger.warning(
                "engine for tier %s emitted unknown defect code %r; dropped",
                tier,
                defect.code,
            )
            continue
        if defect.id in seen:
            continue
        seen.add(defect.id)

        conformed.append(
            replace(
                defect,
                criterion_id=definition.criterion_id,
                severity=definition.severity,
                tier=tier,
            )
        )

    return conformed


def run_tier(
    tier: TierId,
    protocol: ProtocolDoc,
    dictionary: Dictionary,
    engine_override: str | None = None,
) -> tuple[list[Defect], TierInfo]:
    """Run one tier over `protocol` and describe what happened.

    Returns the tier's defects and its provenance. NEVER raises: a misconfigured or
    crashing engine comes back as `TierInfo(status="error", error=...)` with no defects,
    so the caller can still assemble a report from whatever the other tier produced.

    `engine_override` picks the engine for this call only (per-request «real vs stub»
    toggle), without touching the env default or other requests.

    The returned `status` is always "fresh" on success — the engine has just run against
    exactly these values. Deciding that a CARRIED-OVER tier has gone stale is the
    caller's job, because only the caller knows what the protocol looks like now.
    """
    current_hash = content_hash(protocol.values or {})
    configured = engine_override or engine_name(tier)

    try:
        engine = resolve_engine(tier, override=engine_override)
    except Exception as exc:
        logger.error("cannot resolve %s engine: %s", tier, exc)
        return [], TierInfo(
            engine=configured,
            generated_at=_now_iso(),
            content_hash=current_hash,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )

    try:
        produced = engine.analyze(protocol, dictionary)
    except Exception as exc:
        logger.exception("engine %s failed on tier %s", engine.name, tier)
        return [], TierInfo(
            engine=engine.name,
            generated_at=_now_iso(),
            content_hash=current_hash,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )

    return conform_defects(produced, dictionary, tier), TierInfo(
        engine=engine.name,
        generated_at=_now_iso(),
        content_hash=current_hash,
        status="fresh",
        error=None,
    )


__all__ = [
    "DEFAULT_HEAVY_ENGINE",
    "DEFAULT_LIGHT_ENGINE",
    "ENGINE_REGISTRY",
    "EngineNotFound",
    "conform_defects",
    "content_hash",
    "engine_name",
    "heavy_engine_name",
    "light_engine_name",
    "resolve_engine",
    "run_tier",
]
