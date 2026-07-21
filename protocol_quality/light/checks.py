"""The light tier's individual checks — small, fast, deterministic, in-process.

Every check here runs on EVERY KEYSTROKE (debounced ~500ms), so the budget for the whole
registry is a millisecond or two. That rules out network calls, model loading and file
reads; what is left is string work over the values dict, which is plenty. The light tier
is still REAL ANALYSIS — the split between the tiers is cost and latency, not "rules
versus AI". A future NLP model small enough to run per keystroke belongs here too.

Each check is an object rather than a function so it can carry three things:

    name         stable identifier, used in defect ids and in logs
    criterion_id which of the seven criteria it grades
    reads        the field paths it consumes

`reads` exists so a later optimisation can memoise per changed field without breaking
cross-field checks: a check that reads only `complaints_text` need not re-run when the
doctor edits the medication table, while one that reads both must. Nothing consumes it
yet, and it is declared now because retrofitting it once checks exist is guesswork.

Two hard rules, both enforced structurally by `_finding`:
  * a check may only emit codes that exist in `data/dictionary.json` — the dictionary is
    CLOSED and the engine may not invent codes;
  * `criterion_id` and `severity` come from the dictionary definition, never from the
    check, so the same code always weighs the same wherever it was reported.

Checks attach an `Anchor` whenever the finding is about a specific fragment, and `None`
when it is about an ABSENCE — there is nothing to highlight in a field the doctor never
filled in, and pointing at offset 0 would highlight the wrong thing.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

from protocol_quality.anchors import make_anchor
from protocol_quality.contracts import Anchor, Defect, Dictionary, TierId

TIER: TierId = "light"

# --- Thresholds ---------------------------------------------------------------
# Gathered here rather than buried in the checks: these are the numbers a medical
# reviewer will want to argue about, and they should be arguable in one place.

#: Below this many characters, a complaints entry is a formality rather than a record.
MIN_COMPLAINTS_CHARS = 40

#: Below this, the history of the present illness cannot contain onset, course and prior
#: treatment even in principle.
MIN_ANAMNESIS_CHARS = 80

#: Below this, an objective status cannot cover more than one system.
MIN_OBJECTIVE_STATUS_CHARS = 60

#: A diagnosis shorter than this, with no staging vocabulary in it, is a bare nosology.
MAX_TERSE_DIAGNOSIS_CHARS = 40

#: Shape of an ICD-10 code: a letter, two digits, and an optional one-or-two digit
#: subdivision — I10, E11.9, M54.5.
ICD10_RE = re.compile(r"^[A-Z][0-9]{2}(\.[0-9]{1,2})?$")

#: Vocabulary that makes a diagnosis specific rather than merely named.
_DIAGNOSIS_DETAIL_MARKERS = (
    "стади", "степен", "форм", "фаза", "тяжест", "риск", "ст.", "класс",
    "компенс", "декомпенс", "обострен", "ремисс", "активн", "течени",
)

#: Anything that dates the illness, however loosely. The light tier only asks whether
#: SOMETHING temporal was written; judging whether "довольно давно" is good enough is the
#: heavy tier's job.
_DURATION_MARKERS = (
    "год", "лет", "мес", "недел", "дн", "сут", "час", "давн", "детств",
    "в течение", "впервые", "с 19", "с 20", "около", "назад",
)

#: Symptom timing and course. Used for the complaints field.
_DYNAMICS_MARKERS = _DURATION_MARKERS + (
    "периодическ", "постоянн", "нараста", "усилив", "усилил", "ухудш",
    "улучш", "приступ", "эпизод", "внезапн", "постепенн", "утрен", "вечер", "ноч",
)

#: Colloquialisms that carry no clinical content until they are unpacked.
_LAY_PHRASES = (
    "плохо себя чувствую", "все болит", "всё болит", "не по себе", "мне плохо",
    "давление шалит", "прихватило", "ломит все", "ломит всё", "тяжело",
    "температурит", "знобит", "крутит", "колет в боку", "сердце шалит",
)

#: Stock phrases that make an examination read as a template rather than a record.
_TEMPLATE_PHRASES = (
    "без особенностей", "без патологии", "в норме", "норма", "не изменен",
    "не изменён", "патологии не выявлено",
)

#: Durations that name no term at all. A prescription has to be reviewable.
_VAGUE_DURATIONS = (
    "длительно", "постоянно", "пожизненно", "по необходимости", "по требованию",
    "при необходимости", "до улучшения", "курсом", "неопределенно", "неопределённо",
)

#: Imaging modalities that mean nothing without a region: "УЗИ" of what?
_BARE_MODALITIES = frozenset({
    "узи", "кт", "мрт", "мскт", "ркт", "рентген", "рентгенография", "рг",
    "эхо", "допплер", "уздг", "дуплекс", "сцинтиграфия", "денситометрия",
})


# --- Value access -------------------------------------------------------------
# The values dict comes straight off the wire and every field in it is optional: an
# absent key means "never filled in" and is equivalent to empty for analysis. These
# readers make that uniform so no check has to spell out the isinstance dance.


def text_of(values: Mapping[str, Any], field_id: str) -> str:
    """The raw string in a scalar field, or `""` if it is absent or not a string."""
    value = values.get(field_id)
    return value if isinstance(value, str) else ""


def rows_of(values: Mapping[str, Any], field_id: str) -> list[dict[str, str]]:
    """The rows of a table field, with non-string cells dropped."""
    value = values.get(field_id)
    if not isinstance(value, Sequence) or isinstance(value, str):
        return []
    return [
        {k: v for k, v in row.items() if isinstance(v, str)}
        for row in value
        if isinstance(row, Mapping)
    ]


def items_of(values: Mapping[str, Any], field_id: str) -> list[str]:
    """The items of a list field, non-strings dropped."""
    value = values.get(field_id)
    if not isinstance(value, Sequence) or isinstance(value, str):
        return []
    return [item for item in value if isinstance(item, str)]


def contains_any(haystack: str, needles: Iterable[str]) -> str | None:
    """The needle occurring EARLIEST in `haystack`, case-insensitively, or `None`.

    Earliest rather than longest, because several of these results become anchors and
    the highlight should land where a reader's eye lands first. Length breaks a tie at
    the same offset, so a phrase still wins over a shorter phrase nested inside it
    ("довольно давно" over the "давно" within it) instead of highlighting its tail.
    """
    lowered = haystack.lower()
    best: tuple[int, int, str] | None = None
    for needle in needles:
        index = lowered.find(needle.lower())
        if index < 0:
            continue
        candidate = (index, -len(needle), needle)
        if best is None or candidate < best:
            best = candidate
    return None if best is None else best[2]


def _quote_at(text: str, needle: str) -> str:
    """The verbatim substring of `text` matching a case-insensitively found `needle`.

    Anchors must quote the text AS WRITTEN — the doctor typed "Давление", the marker
    list holds "давлен", and highlighting must reproduce the original casing or the UI's
    quote-search fallback will not find it.
    """
    index = text.lower().find(needle.lower())
    return text[index : index + len(needle)] if index >= 0 else needle


# --- Defect construction ------------------------------------------------------


def _finding(
    dictionary: Dictionary,
    code: str,
    message: str,
    *,
    anchor: Anchor | None = None,
    data: Mapping[str, Any] | None = None,
    discriminator: str = "",
) -> Defect:
    """Build a `Defect` from a dictionary code.

    `criterion_id` and `severity` are read from the dictionary definition rather than
    passed in, which is what makes the closed vocabulary structurally true instead of a
    convention. An unknown code raises `KeyError`: that is a bug in the check, it is
    caught by the engine's per-check guard, and it must be visible in the log rather
    than quietly reported as an invented finding.

    The id is derived from the content of the finding, not from a counter, so re-running
    an unchanged protocol produces byte-identical ids. That keeps React keys stable
    across the debounced re-analyses that fire while the doctor types, and it makes two
    identical findings collapse into one instead of duplicating a chip.
    """
    definition = next((d for d in dictionary.defects if d.code == code), None)
    if definition is None:
        raise KeyError(f"Код дефекта «{code}» отсутствует в словаре")

    digest = hashlib.sha1(
        f"{TIER}|{code}|{discriminator}".encode("utf-8")
    ).hexdigest()[:8]

    return Defect(
        id=f"l-{code.lower()}-{digest}",
        code=code,
        criterion_id=definition.criterion_id,
        severity=definition.severity,
        tier=TIER,
        message=message,
        anchor=anchor,
        data=dict(data or {}),
    )


# Fields that carry actual clinical content. A protocol in which every one of these is
# empty has not been written yet — nothing in it can be assessed.
_CLINICAL_FIELDS = (
    "complaints_text",
    "anamnesis_text",
    "objective_status",
    "diagnosis_text",
    "icd10_code",
)
_CLINICAL_COLLECTIONS = ("lab_tests", "instrumental_tests", "medications_list", "vitals")


def protocol_is_unwritten(values: Mapping[str, Any]) -> bool:
    """True when the protocol carries no clinical content at all.

    This exists because the ordinary per-row checks are all shaped "for each row that
    exists, is it complete?" — so an EMPTY medications table produces no findings and the
    criterion keeps its full 35 points. A blank protocol scored 53/100 with «Лекарственные
    средства» showing green «норма», which is indefensible: a document nobody wrote cannot
    earn points for the heaviest criterion in the model.

    Deliberately narrow. It fires only on the degenerate all-empty case, so it never
    argues with a real protocol where a section is legitimately empty — a patient who
    genuinely needs no therapy is judged by `MED-004`, which weighs an empty prescription
    against an established diagnosis rather than against nothing.
    """
    if any(text_of(values, field).strip() for field in _CLINICAL_FIELDS):
        return False
    if any(rows_of(values, field) for field in _CLINICAL_COLLECTIONS):
        return False
    return not any(items_of(values, "allergies"))


@runtime_checkable
class Check(Protocol):
    """One light-tier check. Deterministic, side-effect free, and fast."""

    name: str
    criterion_id: str
    reads: tuple[str, ...]

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        """Every finding this check sees in `values`. "Nothing wrong" is `[]`."""
        ...


# --- Complaints ---------------------------------------------------------------


class ComplaintsPresenceCheck:
    """Жалобы не зафиксированы вовсе."""

    name = "complaints_presence"
    criterion_id = "complaints"
    reads = ("complaints_text",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        if text_of(values, "complaints_text").strip():
            return []
        return [
            _finding(
                dictionary,
                "CMP-001",
                "Раздел «Жалобы» не заполнен. Жалобы пациента — основание для всего "
                "дальнейшего обследования и лечения.",
                data={"field": "complaints_text"},
            )
        ]


class ComplaintsDetailCheck:
    """Жалобы записаны, но одной строкой."""

    name = "complaints_detail"
    criterion_id = "complaints"
    reads = ("complaints_text",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        text = text_of(values, "complaints_text")
        stripped = text.strip()
        if not stripped or len(stripped) >= MIN_COMPLAINTS_CHARS:
            return []
        return [
            _finding(
                dictionary,
                "CMP-002",
                f"Жалобы описаны слишком коротко ({len(stripped)} симв.): нет "
                f"характера, локализации и условий возникновения симптомов.",
                anchor=make_anchor(values, "complaints_text", stripped),
                data={"length": len(stripped), "threshold": MIN_COMPLAINTS_CHARS},
            )
        ]


class ComplaintsWordingCheck:
    """Немедицинские формулировки в жалобах."""

    name = "complaints_wording"
    criterion_id = "complaints"
    reads = ("complaints_text",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        text = text_of(values, "complaints_text")
        phrase = contains_any(text, _LAY_PHRASES)
        if phrase is None:
            return []
        quote = _quote_at(text, phrase)
        return [
            _finding(
                dictionary,
                "CMP-005",
                f"Формулировка «{quote}» не является клиническим описанием — требуется "
                f"уточнить характер, локализацию и выраженность симптома.",
                anchor=make_anchor(values, "complaints_text", quote),
                data={"phrase": quote},
                discriminator=phrase,
            )
        ]


# --- Anamnesis ----------------------------------------------------------------


class AnamnesisDepthCheck:
    """Анамнез отсутствует или собран поверхностно."""

    name = "anamnesis_depth"
    criterion_id = "anamnesis"
    reads = ("anamnesis_text",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        stripped = text_of(values, "anamnesis_text").strip()
        if len(stripped) >= MIN_ANAMNESIS_CHARS:
            return []
        detail = (
            "раздел не заполнен"
            if not stripped
            else f"всего {len(stripped)} симв."
        )
        return [
            _finding(
                dictionary,
                "ANM-004",
                f"Анамнез заболевания собран поверхностно ({detail}): не прослеживаются "
                f"начало, развитие и предшествующее лечение.",
                data={"length": len(stripped), "threshold": MIN_ANAMNESIS_CHARS},
            )
        ]


class AllergyHistoryCheck:
    """Аллергологический анамнез не заполнен."""

    name = "allergy_history"
    criterion_id = "anamnesis"
    reads = ("allergies",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        if any(item.strip() for item in items_of(values, "allergies")):
            return []
        return [
            _finding(
                dictionary,
                "ANM-002",
                "Аллергологический анамнез не заполнен. Требуется явная запись — "
                "включая «аллергоанамнез не отягощён», если это так.",
                data={"field": "allergies"},
            )
        ]


class DiseaseDurationCheck:
    """В анамнезе нет ни одного указания на давность заболевания."""

    name = "disease_duration"
    criterion_id = "anamnesis"
    reads = ("anamnesis_text",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        text = text_of(values, "anamnesis_text")
        if not text.strip():
            return []  # AnamnesisDepthCheck already speaks for an empty section.
        if contains_any(text, _DURATION_MARKERS) is not None:
            return []
        return [
            _finding(
                dictionary,
                "ANM-001",
                "В анамнезе не указана давность заболевания: нет ни срока, ни даты "
                "начала симптомов.",
                data={"field": "anamnesis_text"},
            )
        ]


# --- Examination --------------------------------------------------------------


class ObjectiveStatusCheck:
    """Объективный статус пуст или описан в одну строку."""

    name = "objective_status"
    criterion_id = "examination"
    reads = ("objective_status",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        stripped = text_of(values, "objective_status").strip()
        if len(stripped) >= MIN_OBJECTIVE_STATUS_CHARS:
            return []
        detail = "не заполнен" if not stripped else f"всего {len(stripped)} симв."
        return [
            _finding(
                dictionary,
                "EXM-001",
                f"Объективный статус {detail}: осмотр по органам и системам не отражён.",
                data={"length": len(stripped), "threshold": MIN_OBJECTIVE_STATUS_CHARS},
            )
        ]


class VitalsCheck:
    """Витальные показатели не зафиксированы либо строка заведена без значения."""

    name = "vitals"
    criterion_id = "examination"
    reads = ("vitals",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        rows = rows_of(values, "vitals")
        filled = [
            row for row in rows if row.get("indicator", "").strip() and row.get("value", "").strip()
        ]
        if not filled:
            return [
                _finding(
                    dictionary,
                    "EXM-003",
                    "Витальные показатели не зафиксированы: нет ни одной заполненной "
                    "строки (АД, ЧСС, ЧДД, температура).",
                    data={"row_count": len(rows)},
                )
            ]

        defects: list[Defect] = []
        for index, row in enumerate(rows):
            indicator = row.get("indicator", "").strip()
            if not indicator or row.get("value", "").strip():
                continue
            defects.append(
                _finding(
                    dictionary,
                    "EXM-003",
                    f"Показатель «{indicator}» внесён без значения.",
                    anchor=make_anchor(values, f"vitals[{index}].indicator", indicator),
                    data={"row_index": index, "indicator": indicator, "empty_column": "value"},
                    discriminator=f"vitals[{index}]",
                )
            )
        return defects


class TemplateExaminationCheck:
    """Осмотр описан штампом."""

    name = "template_examination"
    criterion_id = "examination"
    reads = ("objective_status",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        text = text_of(values, "objective_status")
        stripped = text.strip()
        # Only a SHORT status built out of stock phrases is a template. A long, specific
        # description is allowed to contain "в норме" about one system among many.
        if not stripped or len(stripped) >= 3 * MIN_OBJECTIVE_STATUS_CHARS:
            return []
        phrase = contains_any(text, _TEMPLATE_PHRASES)
        if phrase is None:
            return []
        quote = _quote_at(text, phrase)
        return [
            _finding(
                dictionary,
                "EXM-004",
                f"Описание осмотра шаблонно: «{quote}» в короткой записи не отражает "
                f"состояние конкретного пациента.",
                anchor=make_anchor(values, "objective_status", quote),
                data={"phrase": quote, "length": len(stripped)},
                discriminator=phrase,
            )
        ]


# --- Main diagnosis -----------------------------------------------------------


class DiagnosisPresenceCheck:
    """Диагноз не сформулирован."""

    name = "diagnosis_presence"
    criterion_id = "main_diagnosis"
    reads = ("diagnosis_text",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        if text_of(values, "diagnosis_text").strip():
            return []
        return [
            _finding(
                dictionary,
                "DIA-004",
                "Формулировка основного диагноза отсутствует.",
                data={"field": "diagnosis_text"},
            )
        ]


class Icd10PresenceCheck:
    """Код МКБ-10 не проставлен."""

    name = "icd10_presence"
    criterion_id = "main_diagnosis"
    reads = ("icd10_code",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        if text_of(values, "icd10_code").strip():
            return []
        return [
            _finding(
                dictionary,
                "DIA-001",
                "Код МКБ-10 не указан.",
                data={"field": "icd10_code"},
            )
        ]


class Icd10ShapeCheck:
    """Код МКБ-10 не соответствует формату.

    The closed dictionary has no "код записан неверно" entry, so a malformed code is
    reported under DIA-002 — the code cannot correspond to the wording of the diagnosis
    if it is not a valid code at all. The message says plainly which part is wrong.
    """

    name = "icd10_shape"
    criterion_id = "main_diagnosis"
    reads = ("icd10_code",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        raw = text_of(values, "icd10_code")
        code = raw.strip()
        if not code or ICD10_RE.match(code):
            return []
        return [
            _finding(
                dictionary,
                "DIA-002",
                f"«{code}» не является кодом МКБ-10: ожидается буква, две цифры и, при "
                f"необходимости, уточнение через точку — например I10 или E11.9.",
                anchor=make_anchor(values, "icd10_code", code),
                data={"value": code, "expected_pattern": ICD10_RE.pattern},
            )
        ]


class DiagnosisDetailCheck:
    """Диагноз назван, но не детализирован."""

    name = "diagnosis_detail"
    criterion_id = "main_diagnosis"
    reads = ("diagnosis_text",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        text = text_of(values, "diagnosis_text")
        stripped = text.strip()
        if not stripped or len(stripped) > MAX_TERSE_DIAGNOSIS_CHARS:
            return []
        if contains_any(text, _DIAGNOSIS_DETAIL_MARKERS) is not None:
            return []
        return [
            _finding(
                dictionary,
                "DIA-005",
                "Диагноз не детализирован: не указаны стадия, степень, форма или "
                "тяжесть течения.",
                anchor=make_anchor(values, "diagnosis_text", stripped),
                data={"length": len(stripped)},
            )
        ]


class DiagnosisWithoutComplaintsCheck:
    """Диагноз есть, жалоб нет.

    A cross-field check, and the reason `reads` is a tuple: this one must re-run when
    EITHER field changes.
    """

    name = "diagnosis_without_complaints"
    criterion_id = "main_diagnosis"
    reads = ("diagnosis_text", "complaints_text")

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        diagnosis = text_of(values, "diagnosis_text").strip()
        if not diagnosis or text_of(values, "complaints_text").strip():
            return []
        return [
            _finding(
                dictionary,
                "DIA-003",
                "Диагноз установлен при незаполненном разделе «Жалобы» — обоснование "
                "диагноза в протоколе отсутствует.",
                anchor=make_anchor(values, "diagnosis_text", diagnosis),
                data={"diagnosis": diagnosis},
            )
        ]


# --- Lab ----------------------------------------------------------------------


class LabRationaleCheck:
    """Лабораторное исследование назначено без обоснования."""

    name = "lab_rationale"
    criterion_id = "lab"
    reads = ("lab_tests",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        defects: list[Defect] = []
        for index, row in enumerate(rows_of(values, "lab_tests")):
            test = row.get("test", "").strip()
            if not test or row.get("rationale", "").strip():
                continue
            defects.append(
                _finding(
                    dictionary,
                    "LAB-003",
                    f"Для исследования «{test}» не указано обоснование назначения.",
                    anchor=make_anchor(values, f"lab_tests[{index}].test", test),
                    data={"row_index": index, "test": test, "empty_column": "rationale"},
                    discriminator=f"lab_tests[{index}]",
                )
            )
        return defects


class LabPresenceCheck:
    """Диагноз установлен, лабораторное обследование не назначено."""

    name = "lab_presence"
    criterion_id = "lab"
    reads = ("lab_tests", "diagnosis_text")

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        if not text_of(values, "diagnosis_text").strip():
            return []
        if any(row.get("test", "").strip() for row in rows_of(values, "lab_tests")):
            return []
        return [
            _finding(
                dictionary,
                "LAB-001",
                "При установленном диагнозе не назначено ни одного лабораторного "
                "исследования.",
                data={"field": "lab_tests"},
            )
        ]


# --- Instrumental -------------------------------------------------------------


class InstrumentalRationaleCheck:
    """Инструментальное исследование назначено без обоснования.

    Reported as INS-002 «назначено необоснованно»: the closed dictionary has no separate
    "обоснование не заполнено" code for this criterion, and an order carrying no stated
    reason is exactly an unjustified order from a reviewer's point of view.
    """

    name = "instrumental_rationale"
    criterion_id = "instrumental"
    reads = ("instrumental_tests",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        defects: list[Defect] = []
        for index, row in enumerate(rows_of(values, "instrumental_tests")):
            test = row.get("test", "").strip()
            if not test or row.get("rationale", "").strip():
                continue
            defects.append(
                _finding(
                    dictionary,
                    "INS-002",
                    f"Для исследования «{test}» не указано обоснование назначения.",
                    anchor=make_anchor(
                        values, f"instrumental_tests[{index}].test", test
                    ),
                    data={"row_index": index, "test": test, "empty_column": "rationale"},
                    discriminator=f"instrumental_tests[{index}]",
                )
            )
        return defects


class InstrumentalAreaCheck:
    """Названа модальность без области исследования."""

    name = "instrumental_area"
    criterion_id = "instrumental"
    reads = ("instrumental_tests",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        defects: list[Defect] = []
        for index, row in enumerate(rows_of(values, "instrumental_tests")):
            test = row.get("test", "").strip()
            normalised = test.lower().rstrip(".").replace("-", "")
            if not test or normalised not in _BARE_MODALITIES:
                continue
            defects.append(
                _finding(
                    dictionary,
                    "INS-003",
                    f"«{test}» назначено без указания области исследования.",
                    anchor=make_anchor(
                        values, f"instrumental_tests[{index}].test", test
                    ),
                    data={"row_index": index, "test": test},
                    discriminator=f"instrumental_tests[{index}]",
                )
            )
        return defects


# --- Medications --------------------------------------------------------------


class MedicationCompletenessCheck:
    """У назначенного препарата не заполнены дозировка, кратность или длительность.

    Emits one finding per missing cell rather than one per row: each maps to its own
    dictionary code, and a doctor fixing the protocol wants to know which of the three
    is missing without opening the row.
    """

    name = "medication_completeness"
    criterion_id = "medications"
    reads = ("medications_list",)

    #: column -> (code, what is missing, in the genitive for the message)
    _REQUIRED = (
        ("dose", "MED-001", "дозировка"),
        ("frequency", "MED-003", "кратность приёма"),
        ("duration", "MED-002", "длительность курса"),
    )

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        defects: list[Defect] = []
        for index, row in enumerate(rows_of(values, "medications_list")):
            drug = row.get("drug", "").strip()
            if not drug:
                continue
            for column, code, label in self._REQUIRED:
                if row.get(column, "").strip():
                    continue
                defects.append(
                    _finding(
                        dictionary,
                        code,
                        f"Для препарата «{drug}» не заполнена {label}.",
                        anchor=make_anchor(
                            values, f"medications_list[{index}].drug", drug
                        ),
                        data={"row_index": index, "drug": drug, "empty_column": column},
                        discriminator=f"medications_list[{index}].{column}",
                    )
                )
        return defects


class MedicationDurationClarityCheck:
    """Длительность курса указана словом, а не сроком."""

    name = "medication_duration_clarity"
    criterion_id = "medications"
    reads = ("medications_list",)

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        defects: list[Defect] = []
        for index, row in enumerate(rows_of(values, "medications_list")):
            drug = row.get("drug", "").strip()
            duration = row.get("duration", "").strip()
            if not drug or not duration:
                continue  # MedicationCompletenessCheck owns the empty case.
            phrase = contains_any(duration, _VAGUE_DURATIONS)
            if phrase is None:
                continue
            quote = _quote_at(duration, phrase)
            defects.append(
                _finding(
                    dictionary,
                    "MED-002",
                    f"Длительность приёма препарата «{drug}» указана неопределённо: "
                    f"«{quote}». Требуется конкретный срок или дата пересмотра терапии.",
                    anchor=make_anchor(
                        values, f"medications_list[{index}].duration", quote
                    ),
                    data={"row_index": index, "drug": drug, "duration": duration},
                    discriminator=f"medications_list[{index}].duration.vague",
                )
            )
        return defects


#: Every light check, in execution order. A tuple, because the order determines the
#: order of the defect chips in the UI and that should be stable and reviewable rather
#: than an accident of dict construction. Grouped by criterion, heaviest criterion first,
#: matching the sidebar the specialist is reading alongside.
# --- Unwritten protocol -------------------------------------------------------
#
# Three criteria are graded only by inspecting rows that exist, so an empty section is
# invisible to them. These close that hole for the all-empty case; see
# `protocol_is_unwritten` for why the trigger is deliberately this narrow.


class UnwrittenMedicationsCheck:
    """Протокол не заполнен: назначений нет."""

    name = "unwritten_medications"
    criterion_id = "medications"
    reads = _CLINICAL_FIELDS + _CLINICAL_COLLECTIONS

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        if not protocol_is_unwritten(values):
            return []
        return [
            _finding(
                dictionary,
                "MED-004",
                "Протокол не заполнен: лекарственные назначения отсутствуют.",
                data={"field": "medications_list"},
            )
        ]


class UnwrittenLabCheck:
    """Протокол не заполнен: лабораторных исследований нет."""

    name = "unwritten_lab"
    criterion_id = "lab"
    reads = _CLINICAL_FIELDS + _CLINICAL_COLLECTIONS

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        if not protocol_is_unwritten(values):
            return []
        return [
            _finding(
                dictionary,
                "LAB-001",
                "Протокол не заполнен: лабораторные исследования не назначены.",
                data={"field": "lab_tests"},
            )
        ]


class UnwrittenInstrumentalCheck:
    """Протокол не заполнен: инструментальных исследований нет."""

    name = "unwritten_instrumental"
    criterion_id = "instrumental"
    reads = _CLINICAL_FIELDS + _CLINICAL_COLLECTIONS

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        if not protocol_is_unwritten(values):
            return []
        return [
            _finding(
                dictionary,
                "INS-001",
                "Протокол не заполнен: инструментальные исследования не назначены.",
                data={"field": "instrumental_tests"},
            )
        ]


CHECK_REGISTRY: tuple[Check, ...] = (
    MedicationCompletenessCheck(),
    MedicationDurationClarityCheck(),
    DiagnosisPresenceCheck(),
    Icd10PresenceCheck(),
    Icd10ShapeCheck(),
    DiagnosisDetailCheck(),
    DiagnosisWithoutComplaintsCheck(),
    ObjectiveStatusCheck(),
    VitalsCheck(),
    TemplateExaminationCheck(),
    AnamnesisDepthCheck(),
    AllergyHistoryCheck(),
    DiseaseDurationCheck(),
    LabRationaleCheck(),
    LabPresenceCheck(),
    UnwrittenMedicationsCheck(),
    UnwrittenLabCheck(),
    UnwrittenInstrumentalCheck(),
    InstrumentalRationaleCheck(),
    InstrumentalAreaCheck(),
    ComplaintsPresenceCheck(),
    ComplaintsDetailCheck(),
    ComplaintsWordingCheck(),
)


__all__ = [
    "CHECK_REGISTRY",
    "ICD10_RE",
    "MAX_TERSE_DIAGNOSIS_CHARS",
    "MIN_ANAMNESIS_CHARS",
    "MIN_COMPLAINTS_CHARS",
    "MIN_OBJECTIVE_STATUS_CHARS",
    "TIER",
    "Check",
    "contains_any",
    "items_of",
    "rows_of",
    "text_of",
]
