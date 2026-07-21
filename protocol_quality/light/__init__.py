"""The light tier: analysis cheap enough to run on every keystroke.

`checks` holds the individual heuristics and `engine` runs them behind the
`QualityEngine` protocol. The tier boundary is about COST AND LATENCY, not technique —
anything that fits inside a debounced ~500ms per-keystroke budget belongs here,
including NLP, and anything that does not belongs in `protocol_quality.heavy`.
"""

from __future__ import annotations

from protocol_quality.light.checks import CHECK_REGISTRY, Check
from protocol_quality.light.engine import StubLightEngine

__all__ = ["CHECK_REGISTRY", "Check", "StubLightEngine"]
