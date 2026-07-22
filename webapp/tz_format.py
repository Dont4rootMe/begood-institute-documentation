"""The §6 output format — the document the customer grades us on.

§10 of the ТЗ requires the prototype to emit its verdict "в требуемом формате", and §6
fixes that format down to the literal:

    {
      "критерии": {
        "Жалобы": {"статус": "жёлтый", "дефекты": ["Жалобы: В разделе жалобы присутствуют сокращения."]},
        "Основной диагноз": {"статус": "зелёный", "дефекты": []}
      },
      "балл": 57,
      "уровень": "плохой"
    }

Everything here is therefore a RENDERING of an existing `AnalysisReport`, never a second
computation. Statuses come from `scoring`, formulations come from the dictionary, the
band label comes from the dictionary. This module decides one thing only — the shape and
the order — because that is the only thing §6 adds to facts the system already owns.

WHY THE KEYS ARE STRINGS AND NOT IDS
------------------------------------
«критерии» is keyed by the criterion's Russian `label` and the «дефекты» entries are the
dictionary's `label`s, both verbatim. They are compared character-for-character against
the customer's own labelling — including D62's missing space after the colon — so
nothing here may reflow, re-case or tidy a string. `Criterion.id` and `DefectDef.code`
never appear in this output; they are ours, not theirs.

ORDERING
--------
Criteria are emitted in ascending `Criterion.code` — the customer's own numbering
(101 Жалобы … 112 Лекарственные средства). That is not an arbitrary choice: it is
exactly the order the dataset's «Статусы (эталон)» column uses, so our output diffs
against their labelling line by line. It deliberately differs from `Criterion.order`,
which is descending weight and exists for the sidebar.

JSON objects are unordered by specification, so a consumer that reorders is still
correct — the order is for the humans reading the artefact on the projector.

WHAT §6 DOES NOT CARRY
----------------------
Anchors, per-defect messages, tier provenance, protocol id. `to_tz_format` therefore
accepts anything shaped like a report (see `ReportLike`), and `from_tz_format` returns a
`TzReport` holding exactly what the format carries rather than an `AnalysisReport` with
five fabricated fields. Round-tripping is lossless with respect to §6 itself, which is
the only thing that can honestly be claimed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from protocol_quality.contracts import (
    Criterion,
    CriterionResult,
    Defect,
    DefectDef,
    Dictionary,
    Score,
)
from protocol_quality.scoring import score as run_scoring

#: The three top-level keys, in the order §6 prints them.
KEY_CRITERIA = "критерии"
KEY_STATUS = "статус"
KEY_DEFECTS = "дефекты"
KEY_SCORE = "балл"
KEY_LEVEL = "уровень"


class ReportLike(Protocol):
    """The part of an `AnalysisReport` that §6 actually reads.

    Structural rather than nominal so that `AnalysisReport` and `TzReport` both satisfy
    it without either importing the other. Nothing here needs a tier, an anchor or a
    protocol id, and requiring them would force `from_tz_format` to invent them.
    """

    score: Score
    criteria: tuple[CriterionResult, ...]
    defects: tuple[Defect, ...]


@dataclass(frozen=True, slots=True)
class TzReport:
    """Everything a §6 document contains, and nothing it does not.

    What is missing relative to `AnalysisReport` is missing from the format, not from
    this class: §6 carries no anchors, no per-defect wording, no tier provenance and no
    protocol id. Reconstructing an `AnalysisReport` from a §6 payload would mean making
    those five things up, so `from_tz_format` returns this instead.
    """

    score: Score
    criteria: tuple[CriterionResult, ...]
    defects: tuple[Defect, ...]


# --- Ordering -----------------------------------------------------------------


def _code_order(criterion: Criterion) -> tuple[int, str]:
    """Sort key reproducing the customer's own criterion numbering.

    Codes are numeric strings ("101".."112"), but they are the customer's data and this
    module will not crash the demo over an unexpected one: anything non-numeric sorts
    last, by text, instead of raising.
    """
    code = criterion.code.strip()
    return (int(code), "") if code.isdigit() else (10**9, code)


def criteria_in_tz_order(dictionary: Dictionary) -> tuple[Criterion, ...]:
    """The seven criteria in §6 order. Public because tests and the UI both assert it."""
    return tuple(sorted(dictionary.criteria, key=_code_order))


# --- Rendering ----------------------------------------------------------------


def to_tz_format(report: ReportLike, dictionary: Dictionary) -> dict[str, Any]:
    """Render a report as the §6 structure.

    All seven criteria always appear, green ones with an empty «дефекты» list — §6
    requires it unconditionally, and a specialist who cannot tell "checked, fine" from
    "not checked" has been given a worse answer than no answer.

    Defects are listed once each, in the order the engine reported them. Two findings of
    the same kind in one section (two undosed medications) are ONE formulation here:
    §6 lists what is wrong with the section, and the dictionary has exactly one string
    for it. The count is not lost — it is in the report's flat `defects` list, which is
    what the UI renders.

    Raises `ValueError` on anything the closed vocabulary cannot express: a defect code
    absent from the dictionary, a criterion missing from the report, an unresolvable
    band. Every one of those is a contract violation upstream, and printing a plausible
    guess into the customer-facing artefact is the one outcome worse than failing.
    """
    defect_labels = {d.code: d.label for d in dictionary.defects}
    by_id = {d.id: d for d in report.defects}
    results = {c.id: c for c in report.criteria}

    criteria_out: dict[str, Any] = {}
    for criterion in criteria_in_tz_order(dictionary):
        result = results.get(criterion.id)
        if result is None:
            raise ValueError(
                f"отчёт не содержит критерий «{criterion.label}» ({criterion.id}); "
                "§6 требует все семь"
            )

        formulations: list[str] = []
        seen: set[str] = set()
        for defect_id in result.defect_ids:
            defect = by_id.get(defect_id)
            if defect is None:
                raise ValueError(
                    f"критерий «{criterion.label}» ссылается на дефект {defect_id!r}, "
                    "которого нет в отчёте"
                )
            if defect.code in seen:
                continue
            label = defect_labels.get(defect.code)
            if label is None:
                raise ValueError(
                    f"дефект {defect.code!r} отсутствует в словаре; §6 допускает только "
                    "формулировки из закрытого словаря"
                )
            seen.add(defect.code)
            formulations.append(label)

        criteria_out[criterion.label] = {
            KEY_STATUS: result.status,
            KEY_DEFECTS: formulations,
        }

    bands = {b.id: b for b in dictionary.bands}
    band = bands.get(report.score.band)
    if band is None:
        raise ValueError(
            f"диапазон {report.score.band!r} отсутствует в словаре; «уровень» напечатать нечем"
        )

    return {
        KEY_CRITERIA: criteria_out,
        KEY_SCORE: report.score.total,
        KEY_LEVEL: band.label,
    }


# --- Reading back -------------------------------------------------------------


def _index_defects(dictionary: Dictionary) -> dict[str, DefectDef]:
    """Formulation -> definition. Formulations are unique; a duplicate is a broken
    dictionary and would silently pick a winner, so it is refused."""
    index: dict[str, DefectDef] = {}
    for definition in dictionary.defects:
        clash = index.get(definition.label)
        if clash is not None:
            raise ValueError(
                f"словарь содержит две одинаковые формулировки: {clash.code} и "
                f"{definition.code} — обратное чтение §6 неоднозначно"
            )
        index[definition.label] = definition
    return index


def from_tz_format(
    payload: Mapping[str, Any], dictionary: Dictionary
) -> TzReport:
    """Read a §6 document back, STRICTLY — the inverse of `to_tz_format`.

    Written for round-trip tests, but strictness makes it a validator too: it accepts a
    payload only if that payload is internally consistent with the scoring rule. Feed it
    the customer's own labelling and it answers the question the whole port rests on —
    does our arithmetic reproduce theirs? (It does, on 420/420 train protocols; see
    `scripts` in the task report and `tests/test_scoring.py`.)

    What is checked, and why each check is worth failing over:
      * exactly the three §6 keys, no more — a stray key means the shape drifted;
      * exactly the seven dictionary criteria as «критерии» keys — §6 requires all
        seven, and an eighth would mean a criterion was invented;
      * every formulation is in the closed dictionary, under the criterion it names;
      * the declared «статус» equals the worst severity actually listed — a criterion
        marked зелёный while listing a красный defect is not a document we can round-trip;
      * the declared «балл» equals what `scoring` computes from those defects.

    Statuses and the total are RECOMPUTED by `scoring`, never copied out of the payload:
    scoring owns that arithmetic, and a reader that trusted the payload's own numbers
    could not detect the disagreement it exists to detect.
    """
    unexpected = set(payload) - {KEY_CRITERIA, KEY_SCORE, KEY_LEVEL}
    if unexpected:
        raise ValueError(f"лишние ключи в документе §6: {sorted(unexpected)}")
    missing = {KEY_CRITERIA, KEY_SCORE, KEY_LEVEL} - set(payload)
    if missing:
        raise ValueError(f"в документе §6 нет ключей: {sorted(missing)}")

    raw_criteria = payload[KEY_CRITERIA]
    if not isinstance(raw_criteria, Mapping):
        raise ValueError(f"«{KEY_CRITERIA}» должен быть объектом")

    by_label = {c.label: c for c in dictionary.criteria}
    expected = set(by_label)
    got = set(raw_criteria)
    if got != expected:
        raise ValueError(
            f"«{KEY_CRITERIA}»: ожидались ровно семь критериев словаря; "
            f"лишние: {sorted(got - expected)}, отсутствуют: {sorted(expected - got)}"
        )

    definitions = _index_defects(dictionary)
    declared: dict[str, str] = {}
    defects: list[Defect] = []

    for criterion in criteria_in_tz_order(dictionary):
        entry = raw_criteria[criterion.label]
        if not isinstance(entry, Mapping):
            raise ValueError(f"«{criterion.label}» должен быть объектом")
        entry_keys = set(entry)
        if entry_keys != {KEY_STATUS, KEY_DEFECTS}:
            raise ValueError(
                f"«{criterion.label}»: ожидались ключи «{KEY_STATUS}» и «{KEY_DEFECTS}», "
                f"получены {sorted(entry_keys)}"
            )

        declared[criterion.id] = str(entry[KEY_STATUS])

        formulations = entry[KEY_DEFECTS]
        if isinstance(formulations, str) or not isinstance(formulations, Sequence):
            raise ValueError(f"«{criterion.label}»: «{KEY_DEFECTS}» должен быть списком")

        for formulation in formulations:
            definition = definitions.get(str(formulation))
            if definition is None:
                raise ValueError(
                    f"«{criterion.label}»: формулировка {formulation!r} отсутствует "
                    "в закрытом словаре"
                )
            if definition.criterion_id != criterion.id:
                raise ValueError(
                    f"«{criterion.label}»: формулировка {formulation!r} принадлежит "
                    f"критерию {definition.criterion_id!r}"
                )
            defects.append(
                Defect(
                    id=f"tz-{len(defects) + 1}",
                    code=definition.code,
                    criterion_id=definition.criterion_id,
                    severity=definition.severity,
                    # §6 carries no tier. "light" is a placeholder that `to_tz_format`
                    # never reads; it exists because `TierId` has no "unknown" member and
                    # inventing one would leak this module's gap into the contract.
                    tier="light",
                    # The specialist-facing wording is not in §6 either; the canonical
                    # formulation is the honest stand-in for it.
                    message=definition.label,
                    anchor=None,
                )
            )

    criteria, score = run_scoring(defects, dictionary)

    for result in criteria:
        if result.status != declared[result.id]:
            raise ValueError(
                f"«{result.label}»: заявлен статус {declared[result.id]!r}, но "
                f"перечисленные дефекты дают {result.status!r}"
            )

    if score.total != payload[KEY_SCORE]:
        raise ValueError(
            f"«{KEY_SCORE}»: в документе {payload[KEY_SCORE]!r}, "
            f"по формуле ТЗ из перечисленных дефектов — {score.total}"
        )

    bands = {b.id: b for b in dictionary.bands}
    band = bands[score.band]
    if band.label != payload[KEY_LEVEL]:
        raise ValueError(
            f"«{KEY_LEVEL}»: в документе {payload[KEY_LEVEL]!r}, "
            f"по баллу {score.total} — {band.label!r}"
        )

    return TzReport(score=score, criteria=tuple(criteria), defects=tuple(defects))


__all__ = [
    "KEY_CRITERIA",
    "KEY_DEFECTS",
    "KEY_LEVEL",
    "KEY_SCORE",
    "KEY_STATUS",
    "ReportLike",
    "TzReport",
    "criteria_in_tz_order",
    "from_tz_format",
    "to_tz_format",
]
