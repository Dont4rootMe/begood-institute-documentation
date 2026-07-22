"""Form of the main diagnosis — «под вопросом» and the ICD-10 coding.

    D06  Основной диагноз: Основной диагноз не формулируется под вопросом.   32× on train
    D03  Основной диагноз: Некорректная кодировка диагноза по МКБ-10         36×

Ported from `research/cmp03_diagnosis.py` (68 defects, F1 0.993). Rules and constants are
carried over unchanged; the port swaps `corpus.Protocol` for `ProtocolDoc`, the local
`Finding` for `Defect`, the reference.xlsx severity lookup for the product dictionary, and
the hard `presence` import for an injected gate.

Both defects resolve cleanly, but for different reasons, and the difference matters.

«Основной диагноз не формулируется под вопросом.»
    A single-cell rule: the diagnosis text contains «?». Across 365 filled sections this
    agrees with the reference in BOTH directions — not one «?» without the defect, not one
    defect without a «?».

«Некорректная кодировка диагноза по МКБ-10»
    THE ONLY CROSS-FIELD CHECK IN THE WHOLE TASK. The section text carries no code —
    verified, 0 of 365 sections contain anything resembling «K29». The code lives in the
    separate metadata field `icd10`, shaped «Хронический поверхностный гастрит (K29.3)».
    The defect is: the morphological form NAMED IN THE TEXT does not match the subrubric
    of the CODE. An oracle reading only its own section catches 5 of 36; reading both
    fields catches 35 of 36.

THE ICD RULE. A diagnosis formulation belongs to exactly one of five classes, and each
class has its own set of admissible K29 subrubrics. The sets are DERIVED FROM TRAIN, not
copied from an ICD manual — see `ALLOWED_CODES`.

Two classes admit TWO codes each, and that is medicine rather than sloppy annotation:
K29.5 «Хронический гастрит неуточнённый» and K29.7 «Гастрит неуточнённый» fit a gastritis
of unstated form equally well; K29.8 «Дуоденит» and K29.9 «Гастродуоденит неуточнённый»
fit a gastroduodenitis equally well. Collapsing either pair to a single code would turn
the pair's second code into a false accusation wholesale — 35 and 28 protocols
respectively, 63 false accusations for nothing.

WHAT THIS MODULE DELIBERATELY DOES NOT DO. The hypotheses "code outside the K29 rubric",
"code missing from the text" and "malformed code" were tested and NOT SUPPORTED on train:
all 420 codes lie in K29, all have a subrubric, no diagnosis text contains a code and that
is not considered a defect. Writing detectors on zero support is guessing. Those exact
cases DO occur in the nine real reference protocols, and there this module stays silent.

THE COST OF BEING WRONG. Both defects are yellow. A false positive on the ICD check
accuses a doctor of a wrong code when the code is right: ten seconds to dismiss, but it
undermines trust in the whole report, because it reads like an arithmetic error rather
than a debatable judgement. A false negative sends a wrong code onward into statistics and
into the insurer's accounting. The doctor SEES the false positive; nobody sees the false
negative. Hence: on anything it cannot parse, this module says nothing.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Callable

from protocol_quality.contracts import Anchor, Defect, Dictionary, ProtocolDoc, TierId

TIER: TierId = "light"

#: The criterion this module grades, and the form field holding its text. Field ids and
#: criterion ids coincide in `form_schema.json`.
CRITERION = "main_diagnosis"

#: The metadata field holding the ICD-10 code and its name on one line. This is the ONLY
#: check in the light tier that reads a field outside its own criterion.
ICD10_FIELD = "icd10"

#: VERBATIM reference formulations. D03 genuinely has no trailing dot. They are matched
#: against `DefectDef.label` character for character to recover the codes, so a typo here
#: raises rather than degrading quality quietly.
DEFECT_QUESTION = "Основной диагноз: Основной диагноз не формулируется под вопросом."
DEFECT_ICD10 = "Основной диагноз: Некорректная кодировка диагноза по МКБ-10"


#: The presence gate's signature: `(criterion_id, section_text) -> is the section empty`.
PresenceGate = Callable[[str, str], bool]


def blank_section(criterion_id: str, text: str) -> bool:
    """Fallback presence gate — TRUE only for whitespace-only text.

    THIS IS NOT THE REAL GATE. The ported `presence` detector also treats stubs
    («диагноз не установлен», «б/о», «-») and invisible-character noise as absent
    sections; this fallback does not, so with it a stubbed section would collect a
    diagnosis defect ON TOP of the presence defect and break the invariant documented on
    `detect()`. It exists so this module can be imported and unit-tested standalone. The
    engine MUST pass the real predicate.
    """
    return not text.strip()


# --------------------------------------------------------------------------------------
# Morphological form of the diagnosis
# --------------------------------------------------------------------------------------

#: Form class -> the regex for its marker in the diagnosis text. Dict order is irrelevant:
#: ALL matching classes are collected, and on ambiguity the module stays silent (see
#: `classify`). The stems are deliberately short («атрофическ», not «атрофический») to
#: survive case endings — and deliberately NOT shorter: «атрофи» would match «с очагами
#: атрофии», where atrophy is merely an incidental finding inside an erosive gastritis,
#: and the class would flip to the wrong one. That exact text is reference protocol №9.
FORM_MARKERS: dict[str, re.Pattern[str]] = {
    "дуоденальный": re.compile(r"(?:гастро)?дуоденит", re.IGNORECASE),
    "атрофический": re.compile(r"атрофическ", re.IGNORECASE),
    "эрозивный": re.compile(r"эрозивн", re.IGNORECASE),
    "поверхностный": re.compile(r"поверхностн", re.IGNORECASE),
}

#: The nosological anchor. Without the word «гастрит»/«дуоденит» in the text the module
#: does NOT classify a form, even when a morphological adjective is present. Otherwise
#: «Эрозивная гастропатия неуточнённой этиологии» (reference protocol №8) would be read as
#: an erosive gastritis and accused — a gastropathy is not a gastritis and its subrubric
#: is different.
ANCHOR = re.compile(r"гастрит|дуоденит", re.IGNORECASE)

#: Form class -> admissible K29 subrubrics.
#:
#: WHERE THIS TABLE COMES FROM: it is DERIVED FROM THE 420 LABELLED TRAINING PROTOCOLS,
#: not transcribed from an ICD-10 manual. A code is admissible for a class if it occurred
#: with that class AT LEAST ONCE WITHOUT the ICD defect. The rule is asymmetric on
#: purpose: one clean protocol proves the pair is legal, while one labelled protocol is
#: only a suspicion. Errors therefore fall on the side of silence, and silence is cheaper
#: than an accusation. Support behind each row, and the defects the reference marks:
#:
#:     гастродуоденит / дуоденит        -> K29.8 (43) + K29.9 (35),  0 defects
#:     атрофический гастрит             -> K29.4 (39),               0 defects
#:     эрозивный гастрит (± антральный) -> K29.6 (61),               0 defects
#:     поверхностный гастрит (± антр.)  -> K29.3 (88),               0 defects
#:     гастрит без морфологии           -> K29.5 (28) + K29.7 (36),  1 defect — noise
#:
#: Medically K29.5 and K29.7 are distinguishable, but the annotation accepts both, and
#: arguing with the annotation costs 35 false accusations. The reproduction script is
#: `fit_allowed` in `research/cmp03_diagnosis.py`; re-derive there, paste here.
ALLOWED_CODES: dict[str, frozenset[str]] = {
    "дуоденальный": frozenset({"K29.8", "K29.9"}),
    "атрофический": frozenset({"K29.4"}),
    "эрозивный": frozenset({"K29.6"}),
    "поверхностный": frozenset({"K29.3"}),
    "простой": frozenset({"K29.5", "K29.7"}),
}

#: The code inside the metadata field: «Хронический поверхностный гастрит (K29.3)».
#: [KК] accepts both the latin and the cyrillic letter — they are indistinguishable by eye
#: and are confused routinely in real exports. The subrubric is optional: «(K29)» occurs.
CODE_RE = re.compile(r"\(\s*([KК])\s*(\d{2})(?:\.(\d))?\s*\)")


def parse_code(icd10: str) -> str | None:
    """«Хронический поверхностный гастрит (K29.3)» -> «K29.3». No subrubric -> None.

    None means "nothing to compare against", NOT "all is well": a rubric without a
    subrubric (K29) is compatible with any form of gastritis and there is nothing to
    accuse. The cyrillic К is normalised to latin K, or the comparison against
    `ALLOWED_CODES` would fail silently.
    """
    match = CODE_RE.search(icd10)
    if not match or match.group(3) is None:
        return None
    return f"K{match.group(2)}.{match.group(3)}"


def diagnosis_clause(text: str) -> tuple[str, int]:
    """The sentence naming gastritis/duodenitis, and its offset in the text.

    In train the diagnosis is always a single nosology and this returns the whole text.
    It exists for real protocols, where one cell carries GERD, a gastric erosion and a
    bulbar scar at once — and the morphology has to be read from the clause about the
    gastritis, not from its neighbour.

    When the anchor appears in several sentences the FIRST is returned: diagnoses are
    listed from the main one to the concomitant ones. A hyphenated line break
    («гастродуоде-\\nнит») is stitched back together, or the anchor is torn in half.
    """
    joined = re.sub(r"-\s*\n\s*", "", text)
    offset_shift = joined != text
    for match in re.finditer(r"[^.;\n]+", joined):
        if ANCHOR.search(match.group()):
            # Stitching the break shifts every offset after it, so an honest span can no
            # longer be built: highlighting is switched off, the verdict stands.
            return match.group(), -1 if offset_shift else match.start()
    return "", -1


def classify(text: str) -> tuple[str, tuple[int, int] | None] | None:
    """The diagnosis's morphological class and the span of its marker. None = not parsing.

    None is returned in three cases, all meaning "stay silent":
      * no nosological anchor («Язва 12 перстной кишки», «Эрозивная гастропатия»);
      * more than one form marker («эрозивный атрофический») — which subrubric is primary
        is a doctor's call, not grammar's;
      * anchor present, no marker -> class «простой». That is NOT None, it is a valid class.
    """
    clause, base = diagnosis_clause(text)
    if not clause:
        return None

    hits = {
        name: pattern.search(clause)
        for name, pattern in FORM_MARKERS.items()
        if pattern.search(clause)
    }
    if len(hits) > 1:
        return None

    if not hits:
        anchor = ANCHOR.search(clause)
        assert anchor is not None  # the clause was selected by this very anchor
        match = anchor
        name = "простой"
    else:
        name, match = next(iter(hits.items()))  # type: ignore[assignment]

    span = None if base < 0 else (base + match.start(), base + match.end())
    return name, span


# --------------------------------------------------------------------------------------
# Detector
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Finding:
    """An internal, pre-dictionary result: which formulation and where in the section.

    Kept separate from `Defect` so the rules stay pure functions of text plus code and can
    be tested without a `Dictionary`. `span` is None when there is nothing to highlight.
    """

    formulation: str
    span: tuple[int, int] | None
    reason: str


def _text_of(protocol: ProtocolDoc, field_id: str) -> str:
    """One field's raw text. An absent key means "never filled in" — empty for us."""
    value: Any = (protocol.values or {}).get(field_id)
    return value if isinstance(value, str) else ""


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


def _defect(dictionary: Dictionary, finding: Finding, text: str, data: dict) -> Defect:
    """Assemble a `Defect`, taking criterion and severity from the dictionary definition.

    The id is content-derived rather than a counter, so re-analysing an unchanged protocol
    yields byte-identical ids and the UI's keys stay stable while typing.
    """
    code = _code_of(dictionary, finding.formulation)
    definition = next(d for d in dictionary.defects if d.code == code)

    anchor: Anchor | None = None
    if finding.span is not None:
        start, end = finding.span
        # Both anchors address the DIAGNOSIS TEXT, including the ICD one: the mismatch is
        # between the wording and the code, and the wording is what the doctor can rewrite.
        anchor = Anchor(
            field_id=CRITERION,
            start=start,
            end=end,
            quote=text[start:end],
        )

    digest = hashlib.sha1(
        f"{TIER}|{code}|{CRITERION}|{finding.reason}".encode("utf-8")
    ).hexdigest()[:8]

    return Defect(
        id=f"l-{code.lower()}-{digest}",
        code=code,
        criterion_id=definition.criterion_id,
        severity=definition.severity,
        tier=TIER,
        message=finding.reason,
        anchor=anchor,
        data=data,
    )


def detect(
    protocol: ProtocolDoc,
    dictionary: Dictionary,
    *,
    allowed: dict[str, frozenset[str]] | None = None,
    is_absent: PresenceGate = blank_section,
) -> list[Defect]:
    """Diagnosis-form defects. `allowed` is overridden only by cross-validation.

    PRESENCE GATE — a hard invariant of the reference labelling, not a nicety. When a
    section is empty the reference records EXACTLY ONE defect for it, the presence one,
    and never a second: 319 of 319 cases, no exceptions. Anything fired on top of an empty
    section is a guaranteed false positive. `is_absent` is injected rather than imported so
    the presence port stays the single owner of that decision; see `blank_section` for why
    the default is not production-grade.
    """
    allowed = ALLOWED_CODES if allowed is None else allowed
    text = _text_of(protocol, CRITERION)

    if is_absent(CRITERION, text):
        return []

    findings: list[tuple[Finding, dict]] = []

    mark = text.find("?")
    if mark >= 0:
        findings.append(
            (
                Finding(
                    DEFECT_QUESTION,
                    (mark, mark + 1),
                    "диагноз сформулирован под вопросом — знак «?» в формулировке",
                ),
                {},
            )
        )

    icd10 = _text_of(protocol, ICD10_FIELD)
    code = parse_code(icd10)
    form = classify(text)
    if code is not None and form is not None:
        name, span = form
        codes = allowed.get(name)
        if codes and code not in codes:
            findings.append(
                (
                    Finding(
                        DEFECT_ICD10,
                        span,
                        (
                            f"диагноз описан как «{name}», это подрубрика "
                            f"{'/'.join(sorted(codes))}, а в карте проставлен {code} "
                            f"({icd10})"
                        ),
                    ),
                    {
                        "form": name,
                        "code": code,
                        "expected": sorted(codes),
                        "icd10": icd10,
                    },
                )
            )

    for finding, _ in findings:
        if finding.span is None:
            continue
        start, end = finding.span
        if not 0 <= start < end <= len(text):
            # A span outside its own text means the highlight would lie about which words
            # the accusation is against. Better no report from this check than a wrong one.
            raise AssertionError(f"span {finding.span} вне текста: {text!r}")

    return [_defect(dictionary, finding, text, data) for finding, data in findings]


__all__ = [
    "ALLOWED_CODES",
    "ANCHOR",
    "CODE_RE",
    "CRITERION",
    "DEFECT_ICD10",
    "DEFECT_QUESTION",
    "FORM_MARKERS",
    "Finding",
    "ICD10_FIELD",
    "PresenceGate",
    "blank_section",
    "classify",
    "detect",
    "diagnosis_clause",
    "parse_code",
]
