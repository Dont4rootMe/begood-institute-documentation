"""Data contracts crossing the engine boundary.

This module holds ONLY dataclasses, type aliases and Protocols. No logic, no I/O,
no validation beyond what a constructor trivially does. Anything that computes
something (scoring, hashing, engine dispatch, persistence) lives elsewhere, so that
this file can be read as the specification it is.

Every dataclass carries an explicit `to_dict()` / `from_dict()` pair rather than
relying on `dataclasses.asdict`, because the JSON on the wire is a published
contract shared with a TypeScript frontend: it must round-trip identically and it
must be testable. Field names here match the JSON keys one-for-one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable

#: Version of every JSON document this package reads or writes. Bump when a shape
#: changes incompatibly; documents carry it so old files can be detected.
SCHEMA_VERSION = 1

# --- Vocabularies -------------------------------------------------------------
# These are closed sets. The engine may not invent members of any of them.

#: Quality verdict for a single criterion, and severity of a single defect.
#:
#: The members are the RUSSIAN COLOUR WORDS, not latin tokens, because §6 of the ТЗ
#: fixes the output format down to the literal:
#:     {"Жалобы": {"статус": "жёлтый", "дефекты": [...]}}
#: Holding an id here that has to be translated on the way out would put the same fact
#: in two places and invite them to disagree. `CriterionResult.status` is emitted
#: verbatim. Note «жёлтый» carries ё — the reference справочник and the labelled
#: dataset both spell it that way and both are compared literally.
StatusId = Literal["зелёный", "жёлтый", "красный"]

#: Severity of a defect definition. Deliberately a subset of StatusId: a defect is
#: never «зелёный» — the absence of defects is what makes a criterion green.
Severity = Literal["жёлтый", "красный"]

#: Where a defect definition came from. Everything the customer's reference.xlsx lists
#: is "reference"; "dataset_only" marks the two formulations that appear in the
#: labelled dataset but not in that reference — see `_note_dataset_only` in
#: `dictionary.json`. Scoring treats both identically; the field exists so the
#: discrepancy stays visible instead of being quietly absorbed.
DefectSource = Literal["reference", "dataset_only"]

#: Overall score band. Ids stay latin (they are keys, not display text); the human word
#: the ТЗ requires under «уровень» is the band's `label`.
BandId = Literal["good", "medium", "poor"]

#: Which of the two engine tiers produced or describes something.
#: light = cheap, runs on every keystroke (debounced); heavy = expensive (LLM etc.),
#: runs on blur and on explicit «Проверить». The distinction is cost/latency only —
#: both tiers are real analysis.
TierId = Literal["light", "heavy"]

#: Freshness of a tier's result relative to the protocol as it stands right now.
TierStatus = Literal["fresh", "stale", "error"]

#: A single field's value inside a protocol.
#:   scalar fields (text/textarea/date/select) -> str
#:   list fields                               -> list[str]
#:   table fields                              -> list[dict[column_id, str]]
#:
#: The real protocol form is ten scalar fields and nothing else — the source data is
#: free text, so `list`/`table` are currently unused. They stay in the contract because
#: the renderer already supports them and removing a capability nobody is misusing buys
#: nothing.
FieldValue = "str | list[str] | list[dict[str, str]]"


# --- Dictionary ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Criterion:
    """One of the seven weighted quality criteria. The set is closed and fixed at 7.

    `weight` is the maximum number of points this criterion can COST the total (see
    `scoring`); across all seven criteria the weights sum to exactly 100. `order` is the
    display order (by descending weight), so the UI never has to sort by weight itself.

    Three identifiers, all load-bearing and none derivable from the others:
      * `id`    — stable latin token, safe in JSON keys, URLs and Python;
      * `code`  — the customer's own code from reference.xlsx (101-112), which is how
                  the medical side refers to a criterion in correspondence;
      * `label` — the Russian name, VERBATIM from reference.xlsx. It is the key under
                  «критерии» in the §6 output and it is what the labelled dataset is
                  compared against, so it is data, not decoration. In particular it is
                  «Анамнез текущего заболевания» — the earlier «Анамнез заболевания»
                  matched nothing.
    """

    id: str
    code: str
    label: str
    weight: int
    order: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "code": self.code,
            "label": self.label,
            "weight": self.weight,
            "order": self.order,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Criterion:
        return cls(
            id=str(raw["id"]),
            code=str(raw["code"]),
            label=str(raw["label"]),
            weight=int(raw["weight"]),
            order=int(raw["order"]),
        )


@dataclass(frozen=True, slots=True)
class StatusDef:
    """Display definition of a status. Colour lives in design tokens, not here —
    statuses are semantic and are styled by id."""

    id: StatusId
    label: str

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "label": self.label}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> StatusDef:
        return cls(id=raw["id"], label=str(raw["label"]))


@dataclass(frozen=True, slots=True)
class Band:
    """A score band with an INCLUSIVE integer range: `min <= total <= max`.

    Bands are data precisely so that boundary policy is a one-line edit. The ТЗ
    specifies 88-100 / 60-87 / <=58 and we encode exactly that, gap included: 59 is
    covered by no band and is reachable (Лекарственные средства красный -35 plus Осмотр
    жёлтый -6 lands on it). Inventing coverage in the JSON would hide an open question
    from the customer; `scoring.resolve_band` therefore carries a documented fallback
    for uncovered totals, and that fallback becomes dead code the moment the customer
    answers and someone edits one number here.

    `label` is the word the ТЗ requires under «уровень» — lowercase «хороший» /
    «средний» / «плохой», matching the dataset's «Оценка СКК» column verbatim. It is
    emitted as-is, so there is no latin→Russian mapping table anywhere downstream.
    """

    id: BandId
    label: str
    min: int
    max: int

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "label": self.label, "min": self.min, "max": self.max}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Band:
        return cls(
            id=raw["id"],
            label=str(raw["label"]),
            min=int(raw["min"]),
            max=int(raw["max"]),
        )


@dataclass(frozen=True, slots=True)
class DefectDef:
    """An entry in the CLOSED defect dictionary — 64 of them, generated from
    `data/dataset/reference.xlsx` (62) plus two the dataset uses but the reference omits.

    An engine may only emit `Defect`s whose `code` appears here. `severity` and
    `criterion_id` are properties of the definition, not of the finding, so that the
    same code always weighs the same regardless of which engine reported it.

    `label` IS THE CANONICAL FORMULATION, character for character as the customer wrote
    it, and it is what §6 puts in the «дефекты» array. It is compared literally against
    the reference labelling, so it must never be reflowed, re-cased, or tidied — D62
    genuinely reads «Жалобы:Отсутствие…» with no space after the colon, and fixing that
    typo would cost real F1.
    """

    code: str
    criterion_id: str
    severity: Severity
    label: str
    source: DefectSource = "reference"

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "criterion_id": self.criterion_id,
            "severity": self.severity,
            "label": self.label,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DefectDef:
        return cls(
            code=str(raw["code"]),
            criterion_id=str(raw["criterion_id"]),
            severity=raw["severity"],
            label=str(raw["label"]),
            source=raw.get("source", "reference"),
        )


@dataclass(frozen=True, slots=True)
class Dictionary:
    """The whole reference vocabulary: criteria, statuses, bands and legal defects.

    This is the single source of truth an engine is measured against. `schema_version`
    doubles as `dictionary_version` in a report, so a stored report can be matched to
    the vocabulary that produced it.
    """

    schema_version: int
    criteria: tuple[Criterion, ...]
    statuses: tuple[StatusDef, ...]
    bands: tuple[Band, ...]
    defects: tuple[DefectDef, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "criteria": [c.to_dict() for c in self.criteria],
            "statuses": [s.to_dict() for s in self.statuses],
            "bands": [b.to_dict() for b in self.bands],
            "defects": [d.to_dict() for d in self.defects],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Dictionary:
        return cls(
            schema_version=int(raw.get("schema_version", SCHEMA_VERSION)),
            criteria=tuple(Criterion.from_dict(c) for c in raw["criteria"]),
            statuses=tuple(StatusDef.from_dict(s) for s in raw["statuses"]),
            bands=tuple(Band.from_dict(b) for b in raw["bands"]),
            defects=tuple(DefectDef.from_dict(d) for d in raw["defects"]),
        )


# --- Protocol -----------------------------------------------------------------


@dataclass(slots=True)
class ProtocolDoc:
    """A filled-in appointment protocol — the engine's input.

    `values` maps a form-schema field id to its value. Scalars are strings, list
    fields are `list[str]`, table fields are `list[dict[column_id, str]]`. Absent keys
    mean "never filled in" and are equivalent to empty for analysis purposes.
    """

    id: str
    title: str
    created_at: str
    updated_at: str
    values: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    form_schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "form_schema_version": self.form_schema_version,
            "values": dict(self.values),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ProtocolDoc:
        return cls(
            id=str(raw["id"]),
            title=str(raw["title"]),
            created_at=str(raw["created_at"]),
            updated_at=str(raw["updated_at"]),
            values=dict(raw.get("values") or {}),
            schema_version=int(raw.get("schema_version", SCHEMA_VERSION)),
            form_schema_version=int(raw.get("form_schema_version", SCHEMA_VERSION)),
        )


# --- Findings -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Anchor:
    """A pointer to the exact fragment of protocol text a defect is about.

    `field_id` addresses a value, using a dotted/bracket path for nested ones:
        "complaints_text"              -> a scalar field
        "allergies[0]"                 -> item 0 of a list field
        "medications_list[1].dose"     -> row 1, column "dose" of a table field

    `start`/`end` are character offsets into that value's string (half-open, Python
    slice semantics: `value[start:end] == quote`). `quote` is the exact substring as
    it stood at analysis time.

    Offsets go stale the instant the user types above them; the quote does not. The
    UI therefore trusts offsets first, falls back to searching for `quote`, and if
    both fail shows the defect WITHOUT a highlight — never a highlight on the wrong
    span. Carrying both is what makes that degradation possible.
    """

    field_id: str
    start: int
    end: int
    quote: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_id": self.field_id,
            "start": self.start,
            "end": self.end,
            "quote": self.quote,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Anchor:
        return cls(
            field_id=str(raw["field_id"]),
            start=int(raw["start"]),
            end=int(raw["end"]),
            quote=str(raw["quote"]),
        )


@dataclass(frozen=True, slots=True)
class Defect:
    """A single finding — the ONLY thing an engine produces.

    `code` must exist in the dictionary; `criterion_id` and `severity` are copied from
    that definition so consumers need no second lookup. `message` is the
    human-readable, protocol-specific phrasing shown to the specialist (the dictionary
    `label` is the generic wording). `anchor` is None when the finding is about an
    absence — there is no fragment to highlight.

    `data` is deliberately untyped (`dict[str, Any]`) so an engine can attach new kinds
    of structured evidence without a frontend type change.

    `fix_suggestion` is a short, protocol-specific «как исправить» hint written by the
    LLM advisor (`heavy.fix_advice`) as a POST-STEP over the assembled defect list — not
    by the detecting engine, and only when the heavy tier runs. It is `None` on every
    light-tier, per-keystroke defect and on any defect the advisor did not reach, so the
    UI must render it conditionally.
    """

    id: str
    code: str
    criterion_id: str
    severity: Severity
    tier: TierId
    message: str
    anchor: Anchor | None = None
    data: dict[str, Any] = field(default_factory=dict)
    fix_suggestion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "code": self.code,
            "criterion_id": self.criterion_id,
            "severity": self.severity,
            "tier": self.tier,
            "message": self.message,
            "anchor": self.anchor.to_dict() if self.anchor is not None else None,
            "data": dict(self.data),
            "fix_suggestion": self.fix_suggestion,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Defect:
        anchor = raw.get("anchor")
        fix_suggestion = raw.get("fix_suggestion")
        return cls(
            id=str(raw["id"]),
            code=str(raw["code"]),
            criterion_id=str(raw["criterion_id"]),
            severity=raw["severity"],
            tier=raw["tier"],
            message=str(raw["message"]),
            anchor=Anchor.from_dict(anchor) if anchor else None,
            data=dict(raw.get("data") or {}),
            fix_suggestion=str(fix_suggestion) if fix_suggestion is not None else None,
        )


@dataclass(frozen=True, slots=True)
class CriterionResult:
    """The verdict for one criterion. Produced by scoring, never by an engine.

    All seven criteria always appear in a report, including green ones with an empty
    `defect_ids` — an empty green row is information ("this was checked and it is
    fine"), not a missing entry. §6 of the ТЗ requires all seven under «критерии»
    unconditionally.

    `status` is the WORST severity among this criterion's defects, «зелёный» when there
    are none, and it is emitted verbatim as §6's «статус».

    `earned` is `weight` minus this criterion's single deduction (see `scoring`: at most
    one deduction per criterion, never a sum over defects). The engine side owns this
    arithmetic; the frontend must never recompute it.
    """

    id: str
    label: str
    weight: int
    status: StatusId
    earned: int
    defect_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "weight": self.weight,
            "status": self.status,
            "earned": self.earned,
            "defect_ids": list(self.defect_ids),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CriterionResult:
        return cls(
            id=str(raw["id"]),
            label=str(raw["label"]),
            weight=int(raw["weight"]),
            status=raw["status"],
            earned=int(raw["earned"]),
            defect_ids=tuple(str(x) for x in raw.get("defect_ids") or ()),
        )


@dataclass(frozen=True, slots=True)
class Score:
    """Total score 0-100 and the band it falls into.

    `total` is §6's «балл»; the band's `label` is §6's «уровень». Band is resolved from
    the dictionary's ranges, so band policy stays data-driven.
    """

    total: int
    band: BandId

    def to_dict(self) -> dict[str, Any]:
        return {"total": self.total, "band": self.band}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Score:
        return cls(total=int(raw["total"]), band=raw["band"])


@dataclass(frozen=True, slots=True)
class TierInfo:
    """Provenance and freshness of one tier's contribution to a report.

    The two tiers run at different moments, so parts of a report have different ages.
    Each tier records the `content_hash` of the protocol it actually ran against;
    comparing that to the current protocol's hash yields fresh|stale. The UI shows a
    stale marker, which prevents the failure where a defect chip keeps claiming a
    problem the user has already fixed.

    `status` is "error" when the tier failed outright; `error` then carries the reason
    and any defects from that tier are absent rather than merely stale.
    """

    engine: str
    generated_at: str
    content_hash: str
    status: TierStatus
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "generated_at": self.generated_at,
            "content_hash": self.content_hash,
            "status": self.status,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TierInfo:
        err = raw.get("error")
        return cls(
            engine=str(raw["engine"]),
            generated_at=str(raw["generated_at"]),
            content_hash=str(raw["content_hash"]),
            status=raw["status"],
            error=None if err is None else str(err),
        )


@dataclass(frozen=True, slots=True)
class AnalysisReport:
    """The complete engine output for one protocol — THE ENGINE BOUNDARY.

    `defects` is a FLAT list alongside the nested `criteria`, deliberately: the UI
    resolves `CriterionResult.defect_ids` against it by id and never walks a tree.

    `tiers.heavy` is None when the heavy tier has not run for this protocol yet.
    """

    schema_version: int
    protocol_id: str
    dictionary_version: int
    score: Score
    criteria: tuple[CriterionResult, ...]
    defects: tuple[Defect, ...]
    light: TierInfo
    heavy: TierInfo | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "dictionary_version": self.dictionary_version,
            "score": self.score.to_dict(),
            "criteria": [c.to_dict() for c in self.criteria],
            "defects": [d.to_dict() for d in self.defects],
            "tiers": {
                "light": self.light.to_dict(),
                "heavy": self.heavy.to_dict() if self.heavy is not None else None,
            },
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> AnalysisReport:
        tiers = raw.get("tiers") or {}
        heavy = tiers.get("heavy")
        return cls(
            schema_version=int(raw.get("schema_version", SCHEMA_VERSION)),
            protocol_id=str(raw["protocol_id"]),
            dictionary_version=int(raw["dictionary_version"]),
            score=Score.from_dict(raw["score"]),
            criteria=tuple(CriterionResult.from_dict(c) for c in raw["criteria"]),
            defects=tuple(Defect.from_dict(d) for d in raw["defects"]),
            light=TierInfo.from_dict(tiers["light"]),
            heavy=TierInfo.from_dict(heavy) if heavy else None,
        )


# --- Engine plug point --------------------------------------------------------


@runtime_checkable
class QualityEngine(Protocol):
    """What every analysis engine, in either tier, must implement.

    An engine returns DEFECTS ONLY. It does not score, does not decide criterion
    statuses, and does not know the weights — turning defects into `CriterionResult[]`
    and a `Score` is scoring's job. One owner per fact.

    Implementations must:
      * only emit `Defect.code` values present in `dictionary.defects`;
      * copy `criterion_id` and `severity` from the matching `DefectDef`;
      * set `tier` to their own `tier`;
      * emit ids unique within one analysis run;
      * either supply an `Anchor` whose `quote` is the verbatim substring at
        `[start:end]` of the addressed value, or supply None.

    `analyze` must be deterministic for a given (protocol, dictionary) pair where the
    underlying technique allows it, and must not mutate either argument.

    Tiers, both of which are real analysis — the split is cost/latency, not technique:
      * "light": cheap enough to run on every keystroke (debounced ~500ms), in-process;
      * "heavy": expensive (LLM and similar), runs on field blur and explicit «Проверить».
    """

    name: str
    version: str
    tier: TierId

    def analyze(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        """Return every defect this engine finds in `protocol`. Never raises for
        ordinary "nothing found" — that is an empty list."""
        ...


__all__ = [
    "SCHEMA_VERSION",
    "AnalysisReport",
    "Anchor",
    "Band",
    "BandId",
    "Criterion",
    "CriterionResult",
    "Defect",
    "DefectDef",
    "DefectSource",
    "Dictionary",
    "FieldValue",
    "ProtocolDoc",
    "QualityEngine",
    "Score",
    "Severity",
    "StatusDef",
    "StatusId",
    "TierId",
    "TierInfo",
    "TierStatus",
]
