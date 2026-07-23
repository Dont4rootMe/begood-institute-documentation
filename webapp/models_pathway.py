"""Pydantic v2 models for the «Ассистент врача» pathway endpoints.

Second product of the case, on the same engine as the supervisor tool: the supervisor
highlights defects after the fact, the doctor's assistant leads the doctor along the
clinical path during the appointment. Mechanically it is the SAME defect detector turned
inside out — see `protocol_quality.pathway`, which owns that inversion. This module only
states the wire shape of what that module already computes.

These models are the EXACT mirror of the `to_dict()` output of `PathwayState` /
`PathwayNode` in `protocol_quality.pathway`. Keys on the wire equal the dataclass keys
one-for-one, so `PathwayStateModel.model_validate(state.to_dict())` round-trips without a
translation step. The base forbids unknown keys, so a drift on either side fails loudly
at the HTTP boundary instead of silently dropping a node's `criteria` or `hint`.

The TypeScript interfaces in `webapp/frontend/src/types/pathway.ts` are the mirror image
of this file and must be changed in lockstep.

Endpoint map (see `webapp.pathway_api`):
    POST /api/pathway                        -> PathwayResponse         (PathwayRequest)
    GET  /api/pathway/definition/{icd_prefix} -> PathwayDefinitionModel
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from webapp.models import FormFieldValue

#: Node status, mirroring `protocol_quality.pathway.NodeStatus`.
#:   pending   — the section is empty, the step is not done yet; hint = what is expected.
#:   attention — the section is filled but the detector found a defect; hint = its message.
#:   done      — the section is filled and clean; the step is passed.
#:   locked    — a node after the diagnosis while no K29 diagnosis is set: the path is
#:               collapsed and the hint tells the doctor to make the diagnosis first.
NodeStatus = Literal["pending", "attention", "done", "locked"]


class _PathwayModel(BaseModel):
    """Base for every pathway wire model: reject unknown keys so a contract drift with
    `protocol_quality.pathway` fails at the boundary rather than dropping data."""

    model_config = ConfigDict(extra="forbid")


class PathwayOptionGroup(_PathwayModel):
    """A titled group of click-to-insert variants for a node.

    Used by the H. pylori diagnostics node (invasive vs. non-invasive) and the therapy
    node (triple / quad regimens). These are SUGGESTIONS per the clinical guidelines —
    the customer's hard requirement is that the doctor's free text is never forced into a
    choice and is always saved, so the client offers these for insertion, never selection.
    """

    group: str
    items: list[str]


class PathwayNodeModel(_PathwayModel):
    """One step of the clinical path — the wire mirror of `pathway.PathwayNode.to_dict()`.

    Static fields (`id`..`order`, `criteria`) come from `data/pathways/k29.json`; the
    computed fields (`status`, `hint`) are filled by `pathway.compute_state`. In the raw
    graph returned by the definition endpoint they carry their neutral defaults
    (`status="pending"`, `hint=""`).

    `criterion_id` is the primary protocol section the node binds to — the client scrolls
    the form to that field. `criteria` is every section that affects the node's status; it
    equals `(criterion_id,)` for all nodes except `hp_diagnostics`, which spans «lab +
    instrumental» with any-of semantics (one modality suffices).
    """

    id: str
    title: str
    criterion_id: str
    #: Every section that feeds this node's status. Usually just `[criterion_id]`; the
    #: H. pylori node lists both «lab» and «instrumental» (any-of).
    criteria: list[str]
    #: The pending-hint: what the doctor is expected to add when the section is empty.
    expects: str
    #: Click-to-insert phrases (guideline-backed). Never imposed; free text still wins.
    templates: list[str]
    #: Grouped variants for insertion; empty for nodes that only offer flat templates.
    options: list[PathwayOptionGroup]
    order: int
    status: NodeStatus
    #: What to show the doctor now: `expects` when pending, the detector's message when
    #: attention, the lock explanation when locked, empty when done.
    hint: str


class PathwayStateModel(_PathwayModel):
    """The clinical path laid over one concrete protocol — mirror of
    `pathway.PathwayState.to_dict()`.

    `icd` is the МКБ-10 string read from the protocol. `nodes` are the graph nodes with
    computed `status`/`hint`. `active_id` is the first node not yet `done` (what the doctor
    should do now), or null when the whole path is passed. `progress` is the fraction of
    nodes `done`, 0..1.
    """

    icd: str
    nodes: list[PathwayNodeModel]
    active_id: str | None = None
    progress: float


class PathwayDefinitionModel(_PathwayModel):
    """The raw clinical-path graph, independent of any protocol — a preview of
    `data/pathways/{icd}.json`.

    Its nodes carry the neutral default `status`/`hint`; nothing here has been laid over a
    protocol. Use `POST /api/pathway` to get statuses.
    """

    schema_version: int
    icd_prefix: str
    title: str
    nodes: list[PathwayNodeModel]


class PathwayRequest(_PathwayModel):
    """POST /api/pathway — compute node statuses for `values`.

    STATELESS: the caller sends the current form `values` (unsaved edits included, so the
    panel updates while the doctor types) and gets back the whole `PathwayState`. This is
    the debounced per-keystroke call, the same role `POST /api/analyze` plays for the
    supervisor tool.

    `icd10` is a convenience: when given it overrides `values["icd10"]`, so a client that
    keeps the МКБ-10 code outside the form values need not splice it in. When omitted the
    code is read from `values["icd10"]` as usual. The К29 diagnosis in that code is what
    unrolls the graph.
    """

    values: dict[str, FormFieldValue] = Field(default_factory=dict)
    icd10: str | None = None


class PathwayResponse(_PathwayModel):
    """POST /api/pathway — the computed clinical-path state."""

    pathway: PathwayStateModel


__all__ = [
    "NodeStatus",
    "PathwayDefinitionModel",
    "PathwayNodeModel",
    "PathwayOptionGroup",
    "PathwayRequest",
    "PathwayResponse",
    "PathwayStateModel",
]
