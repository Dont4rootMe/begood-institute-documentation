"""The light-tier engine — cheap enough to run on every keystroke.

Runs `CHECK_REGISTRY` over the protocol and returns the union of what the checks find.
That is all it does: an engine produces DEFECTS ONLY, never a score and never a criterion
status. Scoring owns that arithmetic.

The performance contract is the reason this tier exists. `analyze` is called from a
debounced (~500ms) per-keystroke request, so it must not touch the network, load a model
or read a file — everything it needs is the `values` dict it was handed and the
dictionary it was passed. The check registry is built once at import.

Isolation: each check runs inside its own try/except. A check that throws degrades to
"this check found nothing" and the other nineteen still report. Losing one heuristic is
a bad afternoon; losing the whole light tier while a doctor is typing is a broken
product. The failure is logged, so it is not silent — it is just not fatal.

FOR THE AI TEAM: replacing this class is the supported path to putting real NLP in the
light tier. Honour `QualityEngine` — `analyze(protocol, dictionary) -> list[Defect]`,
codes from the closed dictionary only, `tier="light"` — register the implementation in
`protocol_quality.registry.ENGINE_REGISTRY`, and select it with `BEGOOD_LIGHT_ENGINE`.
Whatever goes here must stay inside a per-keystroke latency budget.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

from protocol_quality.contracts import Defect, Dictionary, ProtocolDoc, TierId
from protocol_quality.light.checks import CHECK_REGISTRY, Check

logger = logging.getLogger(__name__)


class StubLightEngine:
    """Deterministic rule-based light tier.

    "Stub" names its place in the plan, not its quality: the checks it runs are real and
    the findings are the ones a reviewer would raise about structure and completeness.
    What it deliberately cannot do is clinical reasoning across fields — whether the
    diagnosis actually follows from the complaints is the heavy tier's question.
    """

    name = "stub-light"
    version = "1.0.0"
    tier: TierId = "light"

    def __init__(self, checks: tuple[Check, ...] = CHECK_REGISTRY) -> None:
        self._checks = checks

    def analyze(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        defects: list[Defect] = []

        for check in self._checks:
            try:
                # The whole document, not just `values`: a check may need the ICD-10 code
                # to judge the diagnosis text, and passing the bare dict would force each
                # of them to reach back for the rest.
                found = check.run(protocol, dictionary)
            except Exception:
                # One broken check must not cost the user the other four.
                logger.exception(
                    "light check %r failed on protocol %s", check.name, protocol.id
                )
                continue
            defects.extend(found)

        return defects


__all__ = ["StubLightEngine"]
