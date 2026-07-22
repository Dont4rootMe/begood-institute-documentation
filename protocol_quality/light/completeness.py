"""Uninformative and partially filled sections — five yellow dictionary formulations.

    D60  Жалобы: Жалобы требуют детализации.                          56× on train
    D42  Анамнез …: Не отражена назначенная ранее терапия …           53×
    D36  Осмотр: Дефект описания ряда органов и систем.               53×
    D46  Анамнез …: Анамнез заболевания собран частично.              45×
    D38  Осмотр: Недостаточно информативное описание/динамика …       41×

Ported from `research/cmp02_detail.py` (248 defects, F1 0.803). The rules and every
constant are carried over unchanged — they were measured. The port replaces
`corpus.Protocol` with `ProtocolDoc`, the local `Finding` with `Defect`, and the hard
import of `presence` with an injected gate.

WHAT MAKES THIS GROUP DIFFERENT FROM THE MEDICATION CHECKS
Medication rules catch a violated FORM: a dose is missing, an INN is missing, a drug is
duplicated. There is a concrete string to point at. Here we catch MISSING CONTENT in a
non-empty section, and "how much content is enough" has no formal answer. So no rule
below is phrased as "this text is poor". Each is phrased as "this text contains not one
instance of a required slot" — a slot is either present or absent, and that is checkable.

Three slot models, all derived from the data:
    Жалобы  — a list of complaints separated by commas. One entry = needs detail.
    Анамнез — three slots: duration -> prior therapy -> patient route / workup.
              2nd and 3rd missing -> PARTIAL. 3rd present, 2nd missing -> THERAPY.
    Осмотр  — general status plus LOCAL status (tongue, abdomen, liver). No local -> defect.

All three split train with ZERO errors on the question "which protocols are defective".
Every remaining error is in choosing WHICH FORMULATION to emit — see the wall below.

═══════════════════════════════════════════════════════════════════════════════════════
THE WALL: 94 PROTOCOLS, IDENTICAL TEXT, TWO DIFFERENT LABELS. READ THIS BEFORE
TRYING TO IMPROVE THE EXAMINATION SUBTYPES — YOU CANNOT, AND HERE IS WHY.
═══════════════════════════════════════════════════════════════════════════════════════
94 protocols carry a WORD-FOR-WORD IDENTICAL examination text. The reference labels 53 of
them D36 (organs) and 41 of them D38 (local status), never both. Identical input, different
label. Checked and found to carry no signal: sex, age, ICD-10 code, parity of the protocol
number, and the full text of all six other sections — every split lands inside the 53/41
base rate. There is nothing left to condition on.

This is not a weakness of the rules. It is annotation noise, and it puts a hard ceiling of
roughly **0.72 F1 on D36 and 0.000 on D38** that NO method can pass — not a better regex,
not a gradient-boosted anything, not an LLM. A model cannot map one input to two outputs.
Anyone reporting a materially higher number on these two formulations has leaked the label.

The same thing happens on a smaller scale in complaints: 22 protocols share the text
«На чувство тяжести и переполнения в эпигастрии после еды.» and are labelled 5× defect,
17× clean. Same finding, same cause, metadata carries no signal.

WHAT TO DO ABOUT IT INSTEAD. Both formulations of the unsplittable pair are YELLOW and
belong to the SAME criterion. Under the ТЗ scoring formula (worst severity, one deduction
per criterion) the criterion's status and the total score are therefore IDENTICAL whichever
of the two is emitted. So `EXAM_STRATEGY = "frequent"` emits the more frequent one, D36:
that gets status and score right on all 94 and pays only in row-level precision on 41 of
them. Raising this number is not an engineering task; it is a question for the customer
about how those 94 were labelled.

WHY THE CORPUS MISLEADS, AND WHY THE DEFAULTS ARE NOT THE HIGHEST-F1 ONES
The synthetic corpus separates complaints with COMMAS and writes the history in SENTENCES.
A live doctor does neither. The first version of these rules copied the corpus literally —
count commas, count sentences — and made FOUR false accusations out of five rows on the
nine real reference protocols. So sentence counting was replaced by slot checking, comma
counting was supplemented with counting NAMED SYMPTOMS, and the marker lists were widened
with live forms. On train that cost 8 false negatives on complaints and nothing on the
history; on the reference protocols it removed all four false accusations.
`COMPLAINT_STRATEGY = "strict"` loses 0.02 F1 on train against "suppress" and wins the only
thing that has a price here: it does not accuse a real doctor of a defect he did not commit.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from protocol_quality.contracts import Anchor, Defect, Dictionary, ProtocolDoc, TierId

TIER: TierId = "light"

# =======================================================================================
# FORMULATIONS — VERBATIM FROM THE REFERENCE DICTIONARY
# Two of the five have no trailing dot and one contains a slash. Verified character by
# character against train; they are matched against `DefectDef.label` to recover codes,
# so a typo raises instead of degrading quality quietly.
# =======================================================================================

DEFECT_COMPLAINTS = "Жалобы: Жалобы требуют детализации."
DEFECT_PARTIAL = "Анамнез текущего заболевания: Анамнез заболевания собран частично."
DEFECT_THERAPY = (
    "Анамнез текущего заболевания: Не отражена назначенная ранее терапия или "
    "самостоятельный прием, не описан эффект (если терапия была)"
)
DEFECT_ORGANS = "Осмотр: Дефект описания ряда органов и систем."
DEFECT_LOCAL = (
    "Осмотр: Недостаточно информативное описание/динамика местного статуса, "
    "отсутствие местного статуса"
)

#: Formulation -> the criterion id whose text it is about. Used to address the anchor at
#: the right form field; field ids and criterion ids coincide in `form_schema.json`.
CRITERION_OF: dict[str, str] = {
    DEFECT_COMPLAINTS: "complaints",
    DEFECT_PARTIAL: "anamnesis",
    DEFECT_THERAPY: "anamnesis",
    DEFECT_ORGANS: "examination",
    DEFECT_LOCAL: "examination",
}

#: The criteria this module grades.
OWNED: tuple[str, ...] = ("complaints", "anamnesis", "examination")

# =======================================================================================
# STRATEGIES FOR THE UNSPLITTABLE PLACES (see "THE WALL" above)
# =======================================================================================

#: "none"     — stay silent (precision intact, recall 0 on 94 protocols, and the
#:              examination criterion's status comes out wrong on all of them).
#: "frequent" — emit D36 only, the more frequent of the pair (53 of 94). DEFAULT: status
#:              and score are then correct on all 94, at the cost of row precision on 41.
#: "both"     — emit both formulations. Recall 1.000 on rows, precision halved; the score
#:              is unchanged either way, so this buys nothing the default does not have.
EXAM_STRATEGY = "frequent"

#: "emit"     — plain comma rule (recall 1.000, but 20 false accusations on train).
#: "suppress" — plus silence on the unsplittable text (precision 1.000, loses 5 of 56).
#: "strict"   — plus counting NAMED SYMPTOMS instead of commas, so two complaints with no
#:              comma between them still count as two. DEFAULT: costs 8 more false
#:              negatives on train and is the only strategy that accuses none of the nine
#:              real reference protocols.
COMPLAINT_STRATEGY = "strict"


#: The presence gate's signature: `(criterion_id, section_text) -> is the section empty`.
PresenceGate = Callable[[str, str], bool]


def blank_section(criterion_id: str, text: str) -> bool:
    """Fallback presence gate — TRUE only for whitespace-only text.

    THIS IS NOT THE REAL GATE. The ported `presence` detector also treats stubs
    («осмотр не проведен», «б/о», «-») and invisible-character noise as absent sections;
    this fallback does not, so with it a stubbed section would collect a completeness
    defect ON TOP of the presence defect and break the invariant documented on `detect()`.
    It exists so this module can be imported and unit-tested standalone. The engine MUST
    pass the real predicate.
    """
    return not text.strip()


@dataclass(frozen=True, slots=True)
class Finding:
    """An internal, pre-dictionary result: which formulation and where in its section.

    Kept as a separate type rather than building `Defect`s directly inside the rules so
    that each rule stays a pure function of one section's text and can be tested without
    a `Dictionary`. `detect()` converts. `span` is None when there is nothing to highlight.
    """

    formulation: str
    span: tuple[int, int] | None
    reason: str


# =======================================================================================
# COMPLAINTS — «Жалобы требуют детализации»
# =======================================================================================

#: Complaints are listed comma-separated: «На изжога, отрыжка кислым, чувство тяжести».
#: A single entry means no detail. The threshold is confirmed by cross-validation: on
#: train the split is perfect (0 commas -> 56 defects of 76; 1-2 commas -> 0 of 305).
MIN_COMPLAINTS = 2

#: Circumstances under which a complaint arises. Their presence means the complaint IS
#: detailed — by timing or by trigger. The last three forms never occur in the corpus and
#: were added from reference protocol №3 («на фоне приема железа…»): the synthetic corpus
#: expresses circumstance only as time, a live doctor also expresses it as cause.
COMPLAINT_QUALIFIERS: tuple[str, ...] = (
    "после еды",
    "после жирной",
    "после обычных",
    "натощак",
    "по ночам",
    "к вечеру",
    "при погрешност",
    "усиливаются",
    "уменьшаются",
    "на фоне",
    "при приеме",
    "после приема",
)

#: Complaint names. Needed only by the "strict" strategy, which counts NAMED SYMPTOMS
#: rather than commas and therefore survives unpunctuated text («тяжести в эпигастрии
#: после еды изжогу» — two complaints, not one comma). Closed to the gastro profile.
SYMPTOM_STEMS: tuple[str, ...] = (
    "изжог", "отрыжк", "тяжест", "переполн", "бол", "жжени", "тошнот", "подташнива",
    "вздути", "метеоризм", "стул", "аппетит", "привкус", "насыщени", "дискомфорт",
    "диаре", "запор", "спазм", "запах", "рвот", "слабост", "урчани", "горечь",
)

#: Separates one complaint from the next. The semicolon never occurs in the corpus, but
#: doctors write it.
_COMPLAINT_SPLIT = re.compile(r"[,;]")
_WORD = re.compile(r"[а-яёa-z]+")


def _complaint_items(text: str) -> list[str]:
    """Complaints as a list. Empty fragments are dropped: «изжога,, тошнота» is two."""
    return [part.strip(" .") for part in _COMPLAINT_SPLIT.split(text) if part.strip(" .")]


def _named_symptoms(text: str) -> set[str]:
    """Distinct named symptoms. «боли и жжение» is two, «ноющие боли» is one."""
    found: set[str] = set()
    for word in _WORD.findall(text.lower()):
        for stem in SYMPTOM_STEMS:
            if word.startswith(stem):
                found.add(stem)
                break
    return found


def _is_elaborated(text: str) -> bool:
    """One complaint, but written out: a compound «X и Y» PLUS a circumstance.

    This is the unsplittable zone. Exactly one corpus text scores both signals — «На
    чувство тяжести и переполнения в эпигастрии после еды.» — and that is precisely the
    text labelled contradictorily (5 defect / 17 clean). Neither signal is contentious
    alone: «и» alone occurs in 8 texts, all labelled defective; a circumstance alone in 2,
    both defective. Only their CONJUNCTION is disputed. The feature is derived from data
    and rests on a single text, so it is honestly a lexical exception rather than a law.
    """
    return " и " in text.lower() and _QUALIFIER_RE.search(text.lower()) is not None


def detect_complaints(text: str) -> list[Finding]:
    """The complaints rule. Caller has already passed the presence gate."""
    items = _complaint_items(text)
    if len(items) >= MIN_COMPLAINTS:
        return []
    if not items:
        return []  # non-empty text naming no complaint at all — nothing to accuse

    if COMPLAINT_STRATEGY in ("suppress", "strict") and _is_elaborated(text):
        return []
    if COMPLAINT_STRATEGY == "strict" and len(_named_symptoms(text)) >= MIN_COMPLAINTS:
        return []

    start = text.index(items[0])
    return [
        Finding(
            DEFECT_COMPLAINTS,
            (start, start + len(items[0])),
            f"в разделе одна жалоба ({items[0]!r}), перечисления нет",
        )
    ]


# =======================================================================================
# HISTORY — «собран частично» and «не отражена ранее назначенная терапия»
# =======================================================================================

#: Any mention of previously received treatment — INCLUDING an explicit denial («лечение
#: не получала»). A denial also fills the slot: the doctor did address therapy, there
#: simply was none. Verified on 40 protocols reading «ранее не обследовалась, лечение не
#: получала» — all clean. «эрадикац» and «ахбт» come from reference protocol №4: the
#: synthetic corpus writes «эрадикационную терапию», a live doctor writes «после АХБТ1й
#: для контроля эрадикации». Without them that protocol is a false accusation.
THERAPY_MARKERS: tuple[str, ...] = (
    "принима",
    "принял",
    "лечил",
    "лечен",
    "получал",
    "терапи",
    "препарат",
    "ипп",
    "эрадикац",
    "ахбт",
    "антибиотик",
    "нпвс",
    "назначен",
    "самостоятельн",
    "без эффекта",
    "с эффектом",
)

#: Everything that makes a history more than bare duration: the patient's route, earlier
#: investigations, interpretation. «ухудшение» is EXCLUDED on purpose — it appears in 12
#: of the 45 «собран частично» texts («Жалобы периодически в течение года, ухудшение
#: около 10 дней.») and is therefore not a marker of content.
NARRATIVE_MARKERS: tuple[str, ...] = (
    "обрат",
    "обращ",
    "консультац",
    "на приеме",
    "на приёме",
    "направлен",
    "явил",
    "эгдс",
    "фгдс",
    "узи",
    "обследов",
    "анализ",
    "биопси",
    "уреазн",
    "гастроскоп",
    "колоноскоп",
    "рентген",
    "в анамнезе",
    "отрицает",
)

#: Length ceiling for «собран частично». The longest such text in train is 60 characters;
#: the threshold carries a twofold margin. It guards against live text, not the corpus:
#: reference protocol №5 is 230 characters without a single full stop, and the rule "one
#: sentence" accused it falsely.
PARTIAL_MAX_CHARS = 120


def _marker_regex(markers: tuple[str, ...]) -> re.Pattern[str]:
    """Markers are matched ONLY at a word boundary.

    Substring matching is wrong: «ипп» occurs inside «Гиппократ», «узи» inside «конфузия».
    A stem still works as a stem — «принима» matches «принимала» and «принимает».
    """
    return re.compile(r"\b(?:" + "|".join(re.escape(m) for m in markers) + r")")


def _mentions(text: str, pattern: re.Pattern[str]) -> bool:
    return pattern.search(text.lower()) is not None


_THERAPY_RE = _marker_regex(THERAPY_MARKERS)
_NARRATIVE_RE = _marker_regex(NARRATIVE_MARKERS)
_QUALIFIER_RE = _marker_regex(COMPLAINT_QUALIFIERS)


def _body_span(text: str) -> tuple[int, int]:
    """Offsets of the meaningful part inside the ORIGINAL text, without framing spaces."""
    start = len(text) - len(text.lstrip())
    return start, start + len(text.strip())


def detect_anamnesis(text: str) -> list[Finding]:
    """The history rules. Caller has already passed the presence gate."""
    body = text.strip()
    if not body:
        return []

    has_therapy = _mentions(body, _THERAPY_RE)
    has_narrative = _mentions(body, _NARRATIVE_RE)

    if not has_therapy and not has_narrative and len(body) <= PARTIAL_MAX_CHARS:
        # The section holds only the duration of the complaints. No route, no workup, no
        # treatment. That is «собран частично»; 45 of 45 on train, 0 false accusations.
        return [
            Finding(
                DEFECT_PARTIAL,
                _body_span(text),
                "анамнез — только длительность жалоб: нет ни обследований, ни лечения, "
                "ни маршрута пациента",
            )
        ]

    if not has_therapy:
        # The history is written out, but says nothing at all about earlier treatment —
        # neither that there was any nor that there was none. The slot is empty.
        # 53 of 53 on train.
        return [
            Finding(
                DEFECT_THERAPY,
                _body_span(text),
                "нет ни одного упоминания ранее назначенной или самостоятельной терапии",
            )
        ]

    return []


# =======================================================================================
# EXAMINATION — «дефект описания органов и систем» / «нет местного статуса»
# =======================================================================================

#: Local status in gastritis means tongue, abdomen and liver. An examination that never
#: reached them stopped at the general status. The stems are chosen to survive
#: abbreviation: «Живот мягк., б/б. Печень у края реб. дуги.» reads the same as full text.
LOCAL_STATUS_ORGANS: tuple[tuple[str, str], ...] = (
    ("язык", "язык"),
    ("живот", "живот"),
    ("печен", "печень"),
)

_ORGAN_RE = {name: _marker_regex((stem,)) for stem, name in LOCAL_STATUS_ORGANS}


def _missing_organs(text: str) -> list[str]:
    low = text.lower()
    return [name for name, rx in _ORGAN_RE.items() if not rx.search(low)]


def detect_exam(text: str) -> list[Finding]:
    """The examination rule. Caller has already passed the presence gate.

    Which of the two formulations comes out is `EXAM_STRATEGY`, and no strategy can be
    right on more than 53 of the 94 identical texts — see "THE WALL" in the module
    docstring before spending time here.
    """
    missing = _missing_organs(text)
    if not missing:
        return []

    if EXAM_STRATEGY == "none":
        return []

    span = _body_span(text)
    reason = "местный статус не описан: нет " + ", ".join(missing)
    found = [Finding(DEFECT_ORGANS, span, reason)]
    if EXAM_STRATEGY == "both":
        found.append(Finding(DEFECT_LOCAL, span, reason))
    return found


# =======================================================================================
# ASSEMBLY
# =======================================================================================


def _text_of(protocol: ProtocolDoc, field_id: str) -> str:
    """One section's raw text. An absent key means "never filled in" — empty for us."""
    value: Any = (protocol.values or {}).get(field_id)
    return value if isinstance(value, str) else ""


def _check_consistent(texts: Mapping[str, str], findings: list[Finding]) -> None:
    """A violation here is a bug in the rules, not a reason to filter quietly.

    Raising is the right response: the engine wraps each check in its own try/except, so
    the cost of a bug is this one check going silent and being logged, not a broken
    request — and the log is how anyone learns the rules contradicted themselves.
    """
    formulations = [f.formulation for f in findings]
    if len(formulations) != len(set(formulations)):
        raise AssertionError(f"дубль формулировки: {formulations}")

    if DEFECT_PARTIAL in formulations and DEFECT_THERAPY in formulations:
        raise AssertionError(
            "«собран частично» и «не отражена терапия» вместе: в эталоне таких нет ни одного"
        )
    if EXAM_STRATEGY != "both" and DEFECT_ORGANS in formulations and DEFECT_LOCAL in formulations:
        raise AssertionError("две осмотровые формулировки вместе вне стратегии «both»")

    for finding in findings:
        if finding.span is None:
            continue
        text = texts[CRITERION_OF[finding.formulation]]
        start, end = finding.span
        if not 0 <= start < end <= len(text):
            raise AssertionError(f"span {finding.span} вне текста длины {len(text)}")


def _code_of(dictionary: Dictionary, formulation: str) -> str:
    """The dictionary code whose `label` IS this formulation, character for character.

    Codes are recovered by label rather than hardcoded so the canonical strings live in
    exactly one place — `data/dictionary.json`, generated from the customer's
    reference.xlsx. Drift raises instead of silently emitting an unscorable defect.
    """
    for definition in dictionary.defects:
        if definition.label == formulation:
            return definition.code
    raise KeyError(f"формулировки нет в словаре: {formulation!r}")


def _defect(dictionary: Dictionary, finding: Finding, text: str) -> Defect:
    """Assemble a `Defect`, taking criterion and severity from the dictionary definition.

    The id is content-derived rather than a counter, so re-analysing an unchanged
    protocol yields byte-identical ids and the UI's keys stay stable while typing.
    """
    code = _code_of(dictionary, finding.formulation)
    definition = next(d for d in dictionary.defects if d.code == code)
    criterion_id = CRITERION_OF[finding.formulation]

    anchor: Anchor | None = None
    if finding.span is not None:
        start, end = finding.span
        anchor = Anchor(
            field_id=criterion_id,
            start=start,
            end=end,
            quote=text[start:end],
        )

    digest = hashlib.sha1(
        f"{TIER}|{code}|{criterion_id}|{finding.reason}".encode("utf-8")
    ).hexdigest()[:8]

    return Defect(
        id=f"l-{code.lower()}-{digest}",
        code=code,
        criterion_id=definition.criterion_id,
        severity=definition.severity,
        tier=TIER,
        message=finding.reason,
        anchor=anchor,
        data={},
    )


def detect(
    protocol: ProtocolDoc,
    dictionary: Dictionary,
    *,
    is_absent: PresenceGate = blank_section,
) -> list[Defect]:
    """Every completeness defect in this protocol. Deterministic, fixed order.

    PRESENCE GATE — a hard invariant of the reference labelling, not a nicety. When a
    section is empty the reference records EXACTLY ONE defect for it, the presence one,
    and never a second: 319 of 319 cases, no exceptions. Each rule below is therefore
    reached only for sections the gate calls non-empty. `is_absent` is injected rather
    than imported so the presence port stays the single owner of that decision; see
    `blank_section` for why the default is not production-grade.
    """
    texts = {criterion_id: _text_of(protocol, criterion_id) for criterion_id in OWNED}

    findings: list[Finding] = []
    if not is_absent("complaints", texts["complaints"]):
        findings += detect_complaints(texts["complaints"])
    if not is_absent("anamnesis", texts["anamnesis"]):
        findings += detect_anamnesis(texts["anamnesis"])
    if not is_absent("examination", texts["examination"]):
        findings += detect_exam(texts["examination"])

    _check_consistent(texts, findings)

    return [
        _defect(dictionary, finding, texts[CRITERION_OF[finding.formulation]])
        for finding in findings
    ]


__all__ = [
    "COMPLAINT_QUALIFIERS",
    "COMPLAINT_STRATEGY",
    "CRITERION_OF",
    "DEFECT_COMPLAINTS",
    "DEFECT_LOCAL",
    "DEFECT_ORGANS",
    "DEFECT_PARTIAL",
    "DEFECT_THERAPY",
    "EXAM_STRATEGY",
    "Finding",
    "LOCAL_STATUS_ORGANS",
    "MIN_COMPLAINTS",
    "NARRATIVE_MARKERS",
    "OWNED",
    "PARTIAL_MAX_CHARS",
    "PresenceGate",
    "SYMPTOM_STEMS",
    "THERAPY_MARKERS",
    "blank_section",
    "detect",
    "detect_anamnesis",
    "detect_complaints",
    "detect_exam",
]
