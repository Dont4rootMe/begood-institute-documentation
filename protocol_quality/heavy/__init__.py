"""The heavy tier: expensive analysis, run on field blur and on «Проверить».

This is where the LLM goes. `engine.StubHeavyEngine` stands in for it until then and
documents, in its module docstring, exactly what the AI team must replace and which
parts of the contract they must honour.

The tier boundary is COST AND LATENCY, not technique: anything too slow for a debounced
per-keystroke call belongs here, and the UI compensates by marking heavy findings stale
as soon as the text they were computed against changes.
"""

from __future__ import annotations

from protocol_quality.heavy.engine import StubHeavyEngine, heavy_latency_ms

__all__ = ["StubHeavyEngine", "heavy_latency_ms"]
