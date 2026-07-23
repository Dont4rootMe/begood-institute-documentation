"""HTTP router for the «Ассистент врача» clinical-path panel.

Second product of the case, on the same engine as the supervisor tool. The supervisor
(`/api/analyze`) reports defects after the fact; this router turns the SAME defect
detector inside out into guidance during the appointment: an empty section becomes «fill
this in», a partial one becomes the detector's own message, a clean one becomes a passed
step. All of that inversion lives in `protocol_quality.pathway`; this module is only the
thin HTTP wire over it — routing and serialisation, no clinical logic and no scoring.

Two handlers:

    POST /api/pathway                         -> {"pathway": PathwayState}
        Runs the light engine over the request `values`, then lays its defects onto the
        K29 graph. This is the debounced per-keystroke call — the panel refreshes as the
        doctor types — so the CPU-bound work (light engine + `compute_state`) is dispatched
        to a worker thread via `run_in_threadpool`, exactly as `/api/analyze` does, to keep
        the event loop free for everyone else's keystrokes.

    GET  /api/pathway/definition/{icd_prefix} -> raw graph
        The clinical-path graph on its own, for previewing the steps before any protocol
        exists. Node statuses are the neutral defaults; use POST to compute real ones.

WIRING (for the app.py owner). This module only defines `router`; it registers no
exception handlers and reads the dictionary off `app.state`, the same one the lifespan
loads once at startup. Mount it in `create_app` with a single line, and it MUST come
BEFORE `_mount_spa(app)` — right after `app.include_router(api)`:

    app.include_router(api)
    app.include_router(pathway_router)   # <-- add this line
    _mount_spa(app)

Order is load-bearing for the GET handler. `_mount_spa` registers a catch-all
`/{full_path:path}` on GET/HEAD that answers every `/api/...` path it reaches with a 404
(«Неизвестный метод API.»). Routes match in registration order, so mounting this router
AFTER the catch-all lets that 404 shadow `GET /api/pathway/definition/...` (POST is
unaffected — the catch-all is GET/HEAD only). Import it at the top of app.py:

    from webapp.pathway_api import router as pathway_router

Nothing else in app.py needs to change: a 404 here is raised as a plain `HTTPException`,
whose default `{"detail": ...}` body already satisfies the `{detail, code?}` error
contract, so no import from `webapp.app` is needed and there is no circular dependency.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Mapping

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from protocol_quality.contracts import Dictionary, ProtocolDoc
from protocol_quality.dictionary import load_dictionary
from protocol_quality.light.engine import StubLightEngine
from protocol_quality.pathway import Pathway, compute_state, load_pathway
from webapp import settings
from webapp.models_pathway import (
    PathwayDefinitionModel,
    PathwayRequest,
    PathwayResponse,
    PathwayStateModel,
)
from webapp.store import now_iso

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

#: The one clinical path shipped in the first slice. `POST /api/pathway` always lays this
#: graph over the protocol; whether it unrolls is decided by the diagnosis in the values,
#: not by the caller. Other specialties are explicitly out of scope for now (see design).
DEFAULT_ICD_PREFIX = "K29"

#: Directory of clinical-path graphs, one `<prefix>.json` per specialty. Derived from the
#: shared data directory so a checkout works with no environment set, like everything else.
_PATHWAYS_DIRNAME = "pathways"

#: An МКБ-10 rubric prefix, e.g. «K29», «J18». Constrains the path parameter so it can
#: only ever name a file inside the pathways directory — a letter and one-to-three digits,
#: nothing that could climb out with «..» or a slash.
_ICD_PREFIX_RE = re.compile(r"^[A-Za-zА-Яа-я][0-9]{1,3}$")

#: Placeholder id/timestamps for the throwaway document handed to the engine. The pathway
#: request is stateless — nothing is stored — and the light engine ignores metadata, so
#: these never surface anywhere.
_DOC_ID = "pathway"


# --- Helpers ------------------------------------------------------------------


def _pathways_dir() -> Path:
    """Directory holding the clinical-path graphs."""
    return settings.data_dir() / _PATHWAYS_DIRNAME


def _pathway_path(icd_prefix: str) -> Path:
    """Resolve the graph file for an МКБ-10 prefix. Filenames are lowercase («k29.json»)."""
    return _pathways_dir() / f"{icd_prefix.lower()}.json"


def _dictionary(request: Request) -> Dictionary | None:
    """The closed dictionary loaded once at startup, or None if the app has not set it.

    Read off `app.state` — the same instance `/api/analyze` uses — so a mid-session edit
    to the file cannot change the vocabulary halfway through a doctor's work. None (an app
    without the lifespan, e.g. an isolated router test) is handled by loading it lazily
    inside the worker thread, keeping this accessor free of I/O.
    """
    return getattr(request.app.state, "dictionary", None)


def _merge_icd(values: Mapping[str, Any], icd10: str | None) -> dict[str, Any]:
    """Fold an optional top-level `icd10` into the values the engine sees.

    A caller may keep the МКБ-10 code outside the form values; when it does, splice it in
    under the field `compute_state` reads. An explicit `icd10` wins over any already in
    `values`; when omitted, `values` is used untouched.
    """
    merged = dict(values)
    if icd10 is not None:
        merged["icd10"] = icd10
    return merged


def _compute_state(
    values: Mapping[str, Any],
    icd10: str | None,
    dictionary: Dictionary | None,
    pathway: Pathway,
) -> Any:
    """Run the light engine and lay its defects onto the graph. CPU-bound — call in a
    worker thread.

    All the work that touches the engine, the dictionary and the graph is here so the
    event loop never runs any of it: the light engine is the same detector the supervisor
    uses, and `compute_state` inverts its findings into node statuses.
    """
    if dictionary is None:
        dictionary = load_dictionary(settings.dictionary_path())
    merged = _merge_icd(values, icd10)
    stamp = now_iso()
    doc = ProtocolDoc(
        id=_DOC_ID, title="", created_at=stamp, updated_at=stamp, values=merged
    )
    defects = StubLightEngine().analyze(doc, dictionary)
    return compute_state(merged, defects, dictionary, pathway)


def _definition_dict(pathway: Pathway) -> dict[str, Any]:
    """The raw graph as a JSON-ready mapping. `Pathway` has no `to_dict`, only its nodes
    do, so the top-level shape is assembled here — the one place that knows it."""
    return {
        "schema_version": pathway.schema_version,
        "icd_prefix": pathway.icd_prefix,
        "title": pathway.title,
        "nodes": [node.to_dict() for node in pathway.nodes],
    }


# --- Routes -------------------------------------------------------------------


@router.post("/pathway", response_model=PathwayResponse)
async def compute_pathway(request: Request, body: PathwayRequest) -> PathwayResponse:
    """Compute clinical-path node statuses for the submitted `values`.

    `async` where a body-only handler could be `def`: the light engine is the one
    genuinely expensive thing on this path and it fires on every debounced keystroke, so
    it is dispatched explicitly to a worker thread and the event loop stays free.

    Always lays the K29 graph over the protocol; the graph stays collapsed (every node
    after the diagnosis `locked`) until the values carry a diagnosis of group K29 — that
    gate is `compute_state`'s job, not the caller's.
    """
    dictionary = _dictionary(request)
    pathway = load_pathway(_pathway_path(DEFAULT_ICD_PREFIX))
    state = await run_in_threadpool(
        _compute_state, body.values, body.icd10, dictionary, pathway
    )
    return PathwayResponse(pathway=PathwayStateModel.model_validate(state.to_dict()))


@router.get("/pathway/definition/{icd_prefix}", response_model=PathwayDefinitionModel)
async def pathway_definition(icd_prefix: str) -> PathwayDefinitionModel:
    """The raw clinical-path graph for an МКБ-10 prefix, for previewing the steps.

    The prefix is validated against a strict pattern before it touches the filesystem, so
    the path parameter can only ever name a graph file, never climb out of the pathways
    directory. An unknown or unshipped prefix is a 404 in Russian, since a specialist reads it.
    """
    if not _ICD_PREFIX_RE.match(icd_prefix):
        raise HTTPException(
            status_code=404, detail=f"Клинический путь «{icd_prefix}» не найден."
        )
    path = _pathway_path(icd_prefix)
    if not path.is_file():
        raise HTTPException(
            status_code=404, detail=f"Клинический путь «{icd_prefix}» не найден."
        )
    pathway = await run_in_threadpool(load_pathway, path)
    return PathwayDefinitionModel.model_validate(_definition_dict(pathway))


__all__ = ["DEFAULT_ICD_PREFIX", "router"]
