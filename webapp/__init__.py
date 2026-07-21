"""HTTP layer for the protocol quality-control app.

`models` defines every request and response body as a Pydantic v2 model. With no ТЗ
yet, those models ARE the API specification — the FastAPI app, the TypeScript types
in `frontend/src/types` and the fixtures under `data/fixtures/` are all expected to
agree with them.

This layer serialises what `protocol_quality` computes. It never recomputes a score.
"""

from __future__ import annotations

__all__ = ["models"]
