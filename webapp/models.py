"""Pydantic v2 models for every request and response body in the HTTP API.

These models mirror the JSON contract exactly: field names on the wire equal attribute
names here, and optionality is meaningful (`None` and "absent" are distinguished where
the contract distinguishes them). The TypeScript interfaces in
`webapp/frontend/src/types/index.ts` are the mirror image of this file and must be
changed in lockstep.

The vocabularies below mirror `protocol_quality.contracts`, which is where the reasoning
for each of them lives. This file only restates them so that a request body is rejected
at the HTTP boundary rather than deep inside the engine.

The §6 output the ТЗ specifies («критерии»/«балл»/«уровень», Russian keys) is NOT a model
here: it is a rendering of `ReportModel`, produced by `webapp.tz_format`. Declaring it
twice would let the two drift.

Endpoint map:
    GET    /api/bootstrap            -> BootstrapResponse
    POST   /api/protocols            -> CreateProtocolResponse   (CreateProtocolRequest)
    POST   /api/protocols/import     -> CreateProtocolResponse   (multipart file=)
    GET    /api/protocols            -> ProtocolListResponse
    GET    /api/protocols/{id}       -> ProtocolDetailResponse
    PUT    /api/protocols/{id}       -> SaveProtocolResponse     (SaveProtocolRequest)
    DELETE /api/protocols/{id}       -> DeleteResponse
    POST   /api/analyze              -> AnalyzeResponse          (AnalyzeRequest)
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer

# --- Shared vocabularies (closed sets, mirroring protocol_quality.contracts) ---

#: The Russian colour words, not latin tokens — §6 of the ТЗ emits them literally, so
#: translating on the way out would duplicate the fact. See `protocol_quality.contracts`,
#: which this mirrors, for the full reasoning. «жёлтый» carries ё.
StatusId = Literal["зелёный", "жёлтый", "красный"]
Severity = Literal["жёлтый", "красный"]
DefectSource = Literal["reference", "dataset_only"]
BandId = Literal["good", "medium", "poor"]

#: The word the ТЗ prints under «уровень», and the exact vocabulary of the dataset's own
#: «Оценка СКК» column. It is a `Band`'s `label`, so typing it here means an edit to the
#: band ranges in `dictionary.json` cannot accidentally invent a fourth grade — only move
#: the boundaries between these three.
Level = Literal["хороший", "средний", "плохой"]

TierId = Literal["light", "heavy"]
TierStatus = Literal["fresh", "stale", "error"]

#: The form the app actually ships is ten scalar fields — three `text` and seven
#: `textarea`. The remaining four types stay in the contract because the renderer
#: supports them and the source data (free-text sections) could grow structure later;
#: they are unused today, not deprecated.
FieldType = Literal["text", "textarea", "date", "select", "list", "table"]
ColumnType = Literal["text", "date", "select"]

#: One field's value. Scalars are strings, list fields are `list[str]`, table fields
#: are `list[dict[column_id, str]]`. Everything is a string at the leaves: the form is
#: free-text medical documentation, and coercing types would lose what the doctor typed.
FormFieldValue = str | list[str] | list[dict[str, str]]


class _Model(BaseModel):
    """Base for every wire model: reject unknown keys so a contract drift on either
    side fails loudly at the boundary instead of silently dropping data."""

    model_config = ConfigDict(extra="forbid")


class _OmitNoneModel(_Model):
    """Base for models whose optional keys mean "absent", not "null".

    The form schema's type-specific keys (`rows`, `options`, `item_label`, `columns`,
    `criterion_id`) are omitted entirely for field types that do not use them — a
    `text` field has no `rows`, and emitting `"rows": null` would make the TypeScript
    mirror declare `rows?: number | null` instead of the honest `rows?: number`.

    This is NOT applied to report models: there, `score`, `anchor` and `error` are
    explicitly nullable and must serialise as `null`, because "analysed and found
    nothing to point at" is different from "key missing".
    """

    @model_serializer(mode="wrap")
    def _omit_none(self, handler: Any) -> dict[str, Any]:
        return {k: v for k, v in handler(self).items() if v is not None}


# --- Dictionary ---------------------------------------------------------------


class CriterionModel(_Model):
    """One of the seven weighted criteria. Weights sum to exactly 100; `order` is the
    display order so the client never sorts by weight itself.

    `code` is the customer's own criterion code from reference.xlsx (101-112); `label`
    is the Russian name verbatim from that file and doubles as the key under «критерии»
    in the §6 output.
    """

    id: str
    code: str
    label: str
    weight: Annotated[int, Field(ge=0, le=100)]
    order: int


class StatusDefModel(_Model):
    """Display definition of a status. Colours are NOT here — statuses are semantic
    and are styled by id from the design tokens.

    `label` is the capitalised form for chips and legends («Жёлтый»); `id` is the
    lowercase word §6 prints verbatim. They differ only in case, and deliberately so:
    the UI must never uppercase `id` itself and ship that to the output.
    """

    id: StatusId
    label: str


class BandModel(_Model):
    """A score band with an INCLUSIVE range (`min <= total <= max`).

    Kept as data so band policy is a one-line edit. The ТЗ's 88-100 / 60-87 / <=58 is
    encoded verbatim, gap included: 59 belongs to no band and the question is open with
    the customer. `label` is the lowercase word the ТЗ requires under «уровень».
    """

    id: BandId
    label: Level
    min: Annotated[int, Field(ge=0, le=100)]
    max: Annotated[int, Field(ge=0, le=100)]


class DefectDefModel(_Model):
    """An entry in the CLOSED defect dictionary (64 entries). Engines may only emit
    these codes, and `label` is the canonical formulation, verbatim."""

    code: str
    criterion_id: str
    severity: Severity
    label: str
    source: DefectSource = "reference"


class DictionaryModel(_Model):
    """The full reference vocabulary sent to the client once, at bootstrap.

    `data/dictionary.json` also carries `_note*` keys — editorial comments explaining
    that the file is generated from reference.xlsx, that two formulations exist only in
    the dataset, and that the ТЗ leaves 59 without a band. They do NOT appear here: they
    are notes to whoever edits the file, not vocabulary, and the app builds this model
    from `Dictionary.to_dict()`, which carries only the vocabulary. Nothing is lost —
    the client has no use for them and never rendered them.
    """

    schema_version: int
    criteria: list[CriterionModel]
    statuses: list[StatusDefModel]
    bands: list[BandModel]
    defects: list[DefectDefModel]


# --- Form schema --------------------------------------------------------------


class SelectOptionModel(_Model):
    """One option of a `select` field or of a `select` table column."""

    value: str
    label: str


class TableColumnModel(_OmitNoneModel):
    """A column of a `table` field. `options` is required when `type` is "select" and
    omitted otherwise."""

    id: str
    label: str
    type: ColumnType
    options: list[SelectOptionModel] | None = None


class FormFieldModel(_OmitNoneModel):
    """One field of the protocol form.

    A single permissive model rather than a discriminated union, because the schema is
    authored by hand as JSON and a loose reader keeps the server out of the business of
    re-validating a file it ships itself. The type-specific keys are:
        textarea -> rows
        select   -> options
        list     -> item_label
        table    -> columns
    The client-side union in `types/index.ts` is the strict view of the same shape.

    `criterion_id` binds the field to a quality criterion. It is absent for header
    fields (patient/doctor metadata), which are not graded. This binding is what lets
    the sidebar show which fields a criterion covers, and what lets anchors be
    validated server-side.
    """

    id: str
    type: FieldType
    label: str
    criterion_id: str | None = None
    rows: int | None = None
    options: list[SelectOptionModel] | None = None
    item_label: str | None = None
    columns: list[TableColumnModel] | None = None


class FormSectionModel(_Model):
    """A titled group of fields, rendered as one block of the form."""

    id: str
    title: str
    fields: list[FormFieldModel]


class FormSchemaModel(_Model):
    """The whole protocol form definition: three metadata fields plus the seven text
    sections named exactly after the criteria.

    `_note` is an editorial comment carried in `data/form_schema.json`; declared for the
    same reason as `DictionaryModel._note` — the file is served verbatim and the base
    model forbids unknown keys.
    """

    schema_version: int
    note: str | None = Field(default=None, alias="_note")
    sections: list[FormSectionModel]

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# --- Protocol -----------------------------------------------------------------


class ProtocolModel(_Model):
    """A stored protocol document.

    `updated_at` doubles as the optimistic-concurrency token: a client echoes back the
    one it last received and the server rejects the save with 409 if it has moved on.
    """

    schema_version: int
    id: str
    title: str
    created_at: str
    updated_at: str
    form_schema_version: int
    values: dict[str, FormFieldValue]


class ProtocolCard(_Model):
    """A protocol as it appears in the history list — enough to render a row without
    fetching the document.

    `score` is None when the protocol has never been analysed. `stale` means the stored
    report was produced against different content than the protocol now holds, so the
    card's score and defect count describe an older version of the text.
    """

    id: str
    title: str
    updated_at: str
    score: ScoreModel | None = None
    defect_count: Annotated[int, Field(ge=0)] = 0
    stale: bool = False


# --- Report (wire mirror of protocol_quality.contracts.AnalysisReport) ---------


class AnchorModel(_Model):
    """Pointer to the exact fragment a defect is about.

    `field_id` is a form field id — "complaints", "medications", "main_diagnosis". The
    path syntax also covers nested values, unused by today's all-scalar form:
        "allergies[0]" | "medications_list[1].dose"
    `start`/`end` are half-open character offsets into that value's string, and `quote`
    is the verbatim substring at analysis time.

    Offsets go stale as soon as the user types above them; the quote does not. The UI
    trusts offsets first, falls back to searching for `quote`, and if both fail renders
    the defect WITHOUT a highlight rather than highlighting the wrong span.
    """

    field_id: str
    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(ge=0)]
    quote: str


class DefectModel(_Model):
    """One finding.

    `message` is the protocol-specific phrasing shown to the specialist; the generic
    wording is the dictionary `label`. `anchor` is null when the finding is about an
    absence and there is nothing to highlight. `data` is deliberately untyped so an
    engine can attach new kinds of evidence without a frontend type change.

    `fix_suggestion` is a short LLM-written «как исправить» hint attached as a post-step
    by `heavy.fix_advice` when the heavy tier runs; it is null on light-tier defects and
    on any the advisor did not reach, so the UI renders it only when present.
    """

    id: str
    code: str
    criterion_id: str
    severity: Severity
    tier: TierId
    message: str
    anchor: AnchorModel | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    fix_suggestion: str | None = None


class CriterionResultModel(_Model):
    """The verdict for one criterion.

    All seven always appear, including «зелёный» ones with empty `defect_ids` — an empty
    green row is information ("checked, and it is fine"), and §6 of the ТЗ requires all
    seven unconditionally.

    `status` is the WORST severity among this criterion's defects. `earned` is `weight`
    minus this criterion's SINGLE deduction (never a sum over defects); the engine owns
    that arithmetic and the frontend must never recompute it.
    """

    id: str
    label: str
    weight: Annotated[int, Field(ge=0, le=100)]
    status: StatusId
    earned: Annotated[int, Field(ge=0, le=100)]
    defect_ids: list[str] = Field(default_factory=list)


class ScoreModel(_Model):
    """Total score 0-100 and the band it falls into."""

    total: Annotated[int, Field(ge=0, le=100)]
    band: BandId


class TierInfoModel(_Model):
    """Provenance and freshness of one tier's contribution.

    The tiers run at different moments, so parts of a report have different ages.
    `content_hash` is the hash of the protocol content this tier actually ran against;
    the server compares it to the current protocol's hash to set `status`. "error"
    means the tier failed and `error` carries the reason.
    """

    engine: str
    generated_at: str
    content_hash: str
    status: TierStatus
    error: str | None = None


class ReportTiersModel(_Model):
    """Per-tier provenance. `heavy` is null until the heavy tier has run."""

    light: TierInfoModel
    heavy: TierInfoModel | None = None


class ReportModel(_Model):
    """A complete analysis result.

    `defects` is a FLAT list alongside the nested `criteria` — deliberately, so the UI
    resolves `defect_ids` by id and never walks a tree.
    """

    schema_version: int
    protocol_id: str
    dictionary_version: int
    score: ScoreModel
    criteria: list[CriterionResultModel]
    defects: list[DefectModel]
    tiers: ReportTiersModel


# --- Requests and responses ---------------------------------------------------


class BootstrapResponse(_Model):
    """GET /api/bootstrap — everything the app needs to render its first frame in one
    round trip: the vocabulary, the form definition, and the history list."""

    dictionary: DictionaryModel
    form_schema: FormSchemaModel
    protocols: list[ProtocolCard]
    #: Extensions this build can import, e.g. [".csv", ".json", ".xlsx"]. Served rather
    #: than hardcoded in the client so that registering a new parser really is a
    #: one-line change: the file picker, its hint text and its client-side rejection
    #: message all follow from this list.
    upload_extensions: list[str]


class CreateProtocolRequest(_Model):
    """POST /api/protocols — create a blank protocol ("создать с нуля").

    `title` is optional; the server generates a default when it is omitted.
    """

    title: str | None = None


class CreateProtocolResponse(_Model):
    """POST /api/protocols and POST /api/protocols/import — id of the new protocol.

    The client navigates to the id and fetches the document, so there is exactly one code
    path for loading a protocol.
    """

    id: str
    #: What the parser could not make sense of, in user-facing Russian. Empty for a
    #: blank protocol and for a clean import.
    #:
    #: A PARTIAL parse is the designed-for outcome — landing the specialist in the form
    #: with six of nine fields filled beats an error page. But that only works if they
    #: are told which three are missing and why. Logging these server-side and returning
    #: nothing leaves the user staring at empty fields with no explanation, which turns a
    #: deliberate feature into silent data loss.
    warnings: list[str] = []


class ProtocolListResponse(_Model):
    """GET /api/protocols — the history list."""

    protocols: list[ProtocolCard]


class ProtocolDetailResponse(_Model):
    """GET /api/protocols/{id} — the document plus its last stored report.

    `report` is null when the protocol has never been analysed. A non-null report may
    still be stale; `report.tiers[*].status` says so per tier.
    """

    protocol: ProtocolModel
    report: ReportModel | None = None


class SaveProtocolRequest(_Model):
    """PUT /api/protocols/{id} — persist edited values.

    `updated_at` is the timestamp the client last saw. The server responds 409 if the
    stored protocol has a newer one, so a second tab cannot silently overwrite a save.
    """

    values: dict[str, FormFieldValue]
    updated_at: str


class SaveProtocolResponse(_Model):
    """PUT /api/protocols/{id} — the saved document and its new concurrency token.

    `updated_at` is duplicated out of `protocol` so the client can refresh its token
    without reaching into the nested object.
    """

    protocol: ProtocolModel
    updated_at: str


class AnalyzeRequest(_Model):
    """POST /api/analyze — run the requested tiers over `values`.

    STATELESS with respect to tiers: the caller says which tiers to run and gets a
    report built from exactly those. `["light"]` is the debounced per-keystroke call;
    `["light", "heavy"]` is field blur and the «Проверить» button.

    `values` — not a protocol id — is the analysis input, so unsaved edits can be
    checked. When `protocol_id` is given the resulting report is also persisted
    against that protocol; when it is omitted nothing is stored.
    """

    protocol_id: str | None = None
    values: dict[str, FormFieldValue]
    tiers: Annotated[list[TierId], Field(min_length=1)] = Field(
        default_factory=lambda: ["light"]
    )
    #: Тумблер «реальное решение». False (по умолчанию) — заглушки stub-light/stub-heavy,
    #: как сейчас на сайте. True — реальные движки light-plus (модули 1–2) и rag-heavy
    #: (RAG + LLM). Выбор действует только на этот запрос, глобальное состояние не трогает.
    real_engines: bool = False


class AnalyzeResponse(_Model):
    """POST /api/analyze — the resulting report."""

    report: ReportModel


class DeleteResponse(_Model):
    """DELETE /api/protocols/{id} — acknowledgement. Idempotent: deleting an already
    deleted protocol is still `{"ok": true}`."""

    ok: bool = True


class ErrorResponse(_Model):
    """Body of any non-2xx response. `detail` is human-readable; `code` is a stable
    machine-readable slug (e.g. "conflict", "not_found", "unsupported_media_type")."""

    detail: str
    code: str | None = None


# Resolve the forward reference from ProtocolCard to ScoreModel, which is declared
# after it (report models are grouped together for readability).
ProtocolCard.model_rebuild()


__all__ = [
    "AnalyzeRequest",
    "AnalyzeResponse",
    "AnchorModel",
    "BandModel",
    "BootstrapResponse",
    "ColumnType",
    "CreateProtocolRequest",
    "CreateProtocolResponse",
    "BandId",
    "CriterionModel",
    "CriterionResultModel",
    "DefectDefModel",
    "DefectModel",
    "DefectSource",
    "DeleteResponse",
    "DictionaryModel",
    "ErrorResponse",
    "FieldType",
    "FormFieldModel",
    "FormFieldValue",
    "FormSchemaModel",
    "FormSectionModel",
    "Level",
    "ProtocolCard",
    "ProtocolDetailResponse",
    "ProtocolListResponse",
    "ProtocolModel",
    "ReportModel",
    "ReportTiersModel",
    "SaveProtocolRequest",
    "SaveProtocolResponse",
    "ScoreModel",
    "Severity",
    "StatusDefModel",
    "StatusId",
    "TierId",
    "TierInfoModel",
    "TierStatus",
]
