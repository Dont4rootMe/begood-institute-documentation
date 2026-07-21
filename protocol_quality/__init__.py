"""Contracts and engine plumbing for medical appointment-protocol quality control.

This package owns the *analysis* side of the product. It deliberately knows nothing
about HTTP, storage, or the frontend: `contracts` defines the shapes that cross the
engine boundary, and engines are plugged in behind the `QualityEngine` Protocol.

Ownership split (one owner per fact):
  * an engine produces DEFECTS ONLY (`QualityEngine.analyze`);
  * scoring turns defects into `CriterionResult[]` + `Score` (module `scoring`);
  * the web layer serialises the result and never recomputes any of it.
"""

from __future__ import annotations

from protocol_quality.contracts import (
    SCHEMA_VERSION,
    AnalysisReport,
    Anchor,
    Band,
    Criterion,
    CriterionResult,
    Defect,
    DefectDef,
    Dictionary,
    ProtocolDoc,
    QualityEngine,
    Score,
    StatusDef,
    TierInfo,
)

__all__ = [
    "SCHEMA_VERSION",
    "AnalysisReport",
    "Anchor",
    "Band",
    "Criterion",
    "CriterionResult",
    "Defect",
    "DefectDef",
    "Dictionary",
    "ProtocolDoc",
    "QualityEngine",
    "Score",
    "StatusDef",
    "TierInfo",
]
