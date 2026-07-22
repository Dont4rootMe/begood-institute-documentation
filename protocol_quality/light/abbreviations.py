"""Abbreviations in «Жалобы» and «Осмотр» — two yellow dictionary formulations.

    D61  Жалобы: В разделе жалобы присутствуют сокращения.
    D39  Осмотр: В разделе данные осмотра присутствуют сокращения.

Ported from `research/cmp01_abbrev.py`, whose measurements this file inherits unchanged.
The detection rules below are NOT to be edited casually: they were measured, and every
constant in them is the residue of an experiment that is written up in the research
module. What changed in the port is plumbing only — `ProtocolDoc` instead of
`corpus.Protocol`, `Defect` instead of the local `Finding`, an injected presence gate
instead of a hard import.

═══════════════════════════════════════════════════════════════════════════════════════
THIS DETECTOR IS THE WEAK ONE. READ BEFORE TRUSTING ITS OUTPUT.
═══════════════════════════════════════════════════════════════════════════════════════
On the 420-protocol training corpus it scores P = R = F1 = 1.000 with zero false
positives over 2940 sections. That number is an artefact of the corpus, not a measure of
the method: every "abbreviated" text in train is a mechanical token-by-token truncation
of a clean text sitting in the same corpus, produced by one generator, and the positive
class of «Осмотр» is literally ONE text repeated 56 times. Separating two sets built that
way is not evidence of anything.

On an honest benchmark of 546 examples the same code scores **F1 0.475, recall 0.312** —
it recognises one of the eight ways a real doctor abbreviates. The one it knows is the
dotted stump («Сост. удовл.»); the dominant real-world style is dotless («Хр гастрит»,
«без пат примесей»), and against that it is largely blind.

A replacement is being built in parallel. THIS FILE IS SHAPED SO THE SWAP IS ONE LINE:
all detection lives behind `detect_abbreviations(criterion_id, text) -> list[Span]`, and
`detect()` below knows nothing about dots, stems or consonants. Point the module-level
`FIND_ABBREVIATIONS` at the new implementation — or re-point the single call inside
`detect()` — and the port is done. Do not scatter the logic back out into `detect()`; the
whole value of this arrangement is that the weak part is a single named thing.

═══════════════════════════════════════════════════════════════════════════════════════
WHAT THE CURRENT IMPLEMENTATION ACTUALLY TESTS (kept from research, verbatim in effect)
═══════════════════════════════════════════════════════════════════════════════════════
A dotted abbreviation must satisfy BOTH conditions; either alone was measured and fails.

(1) MORPHOLOGY — the word is cut at a consonant, so the inflection is gone. Russian
    inflection requires an ending in the syntactic positions where these stumps sit
    («в эпигастр.» needs «-ии»), and truncation removes exactly that ending. A final
    vowel, «ь» or «й» is therefore a veto: «ясное», «еды», «недель», «мягкий» are whole
    word forms. Condition (1) alone would fire on «метеоризм.» at a sentence end.

(2) CONTEXT — what follows the dot is NOT a capital letter. A sentence-ending dot is
    followed by a capital or by end of text; an abbreviation dot is followed by a
    lowercase letter or by punctuation («тошн.,»). End of text is deliberately NOT
    counted as evidence: a trailing dot is indistinguishable from a normal one.
    Condition (2) alone fired 307 times on «Основной диагноз» («H. pylori») and 283
    times on «Анамнез», where the reference labels no abbreviation defect at all.

Exceptions that keep the rule from accusing legitimate writing:
  * a single LATIN letter with a dot is binomial nomenclature — «H. pylori», «E. coli»;
  * `LEGIT` units and measures — «мг.», «мм.», «мин.». Honest caveat: on these two
    criteria the list never fires in train, so it is protection against real data that
    train did NOT validate;
  * slash forms «б/б», «в/в», «п/к» are excluded by the regex's lookbehind, not by a
    filter. The ТЗ names them legitimate medical shorthand.

The third signal, `STUMPS`, is a CLOSED list of dotless stumps. Its recall is unmeasured
(train contains no examples); only its safety is measured — exactly 0 hits across 2940
train sections, so it cannot dilute the precision above. «прав», «лев», «остр», «жал»,
«клин» were tested and REMOVED: they are ordinary Russian words, and each produced a
false accusation on ordinary Russian prose.

Known failure, concrete: «Отмечает метеоризм. стул регулярный.» is a false positive —
zero-ending noun, lowercase sentence start, both conditions satisfied, no abbreviation
present. Train never hits it by luck, not by design. Fixing it needs a word-form
dictionary, which is what the replacement is for.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from protocol_quality.light import abbrev_cascade as cascade
from protocol_quality.contracts import Anchor, Defect, Dictionary, ProtocolDoc, TierId

TIER: TierId = "light"

#: Criterion id -> the VERBATIM dictionary formulation. The strings are matched against
#: `DefectDef.label` character for character to recover the defect code, so a typo here
#: does not degrade quality quietly — it raises `KeyError` at the first hit.
ABBREV_DEFECT: dict[str, str] = {
    "complaints": "Жалобы: В разделе жалобы присутствуют сокращения.",
    "examination": "Осмотр: В разделе данные осмотра присутствуют сокращения.",
}

#: The criteria this module grades. The reference dictionary carries the same wording for
#: four more sections (diagnosis, anamnesis, lab, instrumental), but train labels zero
#: examples there and those criteria belong to other modules — not touched.
OWNED: tuple[str, ...] = ("complaints", "examination")

#: Cyrillic consonants. «й» and «ь» are excluded ON PURPOSE: a word ending in either
#: still carries its inflection and is therefore not a stump («мягкий», «недель»).
CONSONANTS = frozenset("бвгджзклмнпрстфхцчшщ")

#: Legitimate abbreviations of units, measures and references — a dot after these is
#: normal typography. NOT VALIDATED on train (complaints and examination sections in the
#: corpus contain no units); this list is protection against real data only.
LEGIT = frozenset(
    """г гг мм см кг мг мкг мл мин сек ч рт ст т д е пр др руб рис табл
    мкм ммоль моль ед мэкв уд""".split()
)

#: Dotless stumps, a closed list. Every entry is a stem that is NOT a standalone Russian
#: word. Measured: 0 hits on 2940 train sections; recall unmeasured for want of examples.
#: See the module docstring for the five entries that were tested and removed.
STUMPS = frozenset(
    """хр хрон биохим ан пат физ амб стац конс иссл леч набл заб
    гастр абд эпигастр удовл сост созн полож влажн безбол пальп перкут
    отриц увел обсл анам диагн""".split()
)

#: Token followed by a dot. The lookbehind rejects slash forms («б/б»), decimals («19.4»)
#: and abbreviation continuations («мм.рт.ст» — «рт» does not start a token). The
#: lookahead is condition (2): what follows is neither a capital nor end of text.
_DOTTED = re.compile(r"(?<![\w/.\-])([А-Яа-яЁёA-Za-z]{1,12})\.(?=\s*[а-яёa-z,;:.])")

#: A free-standing word with no dot — candidate for the dotless-stump list.
_BARE = re.compile(r"(?<![\w\-])([А-Яа-яЁё]{2,10})(?![\w.\-])")


@dataclass(frozen=True, slots=True)
class Span:
    """One abbreviation found inside one section's text.

    `start`/`end` are offsets into that section's string with Python slice semantics, so
    `text[start:end]` is the highlighted fragment. `kind` records which signal fired,
    which is what makes a false positive diagnosable from the report alone.
    """

    start: int
    end: int
    token: str
    kind: str  # 'точка' | 'основа'


#: The presence gate's signature: `(criterion_id, section_text) -> is the section empty`.
PresenceGate = Callable[[str, str], bool]


def blank_section(criterion_id: str, text: str) -> bool:
    """Fallback presence gate — TRUE only for whitespace-only text.

    THIS IS NOT THE REAL GATE and it is not good enough for production. The ported
    `presence` detector also recognises stubs («осмотр не проведен», «б/о», «-») and
    invisible-character noise as absent sections; this fallback does not, so with it a
    stubbed section would collect an abbreviation defect ON TOP of the presence defect
    and break the invariant documented on `detect()`. It exists so this module can be
    imported and unit-tested on its own. The engine MUST pass the real predicate.
    """
    return not text.strip()


def find_abbreviations(criterion_id: str, text: str) -> list[Span]:
    """Current implementation of the swap point. See `FIND_ABBREVIATIONS`.

    `criterion_id` is accepted and deliberately ignored here — the rules are the same for
    complaints and examination. It is in the signature because a replacement almost
    certainly will care: the two sections are different sublanguages, and a model trained
    per criterion must not be forced to pretend otherwise.
    """
    found: list[Span] = []

    for match in _DOTTED.finditer(text):
        token = match.group(1)
        if token[-1].lower() not in CONSONANTS:
            continue  # whole word form: «ясное.», «еды.», «день.»
        if len(token) == 1 and token.isascii():
            continue  # «H. pylori», «E. coli» — binomial nomenclature, not a defect
        if token.lower() in LEGIT:
            continue  # «мг.», «мм.», «мин.» — legitimate units
        found.append(Span(match.start(1), match.end(0), token, "точка"))

    for match in _BARE.finditer(text):
        if match.group(1).lower() in STUMPS:
            found.append(Span(match.start(1), match.end(1), match.group(1), "основа"))

    found.sort(key=lambda span: span.start)
    return found


def find_abbreviations_v2(criterion_id: str, text: str) -> list[Span]:
    """Морфологический каскад по восьми видам — см. `abbrev_cascade`.

    Пришёл на смену `find_abbreviations` выше, которое узнавало только усечение с точкой.
    На бенчмарке из 546 примеров: F1 0.475 -> 0.770, полнота 0.312 -> 0.691, при этом
    `slash`, `latin`, `hyphen` и `compound` были ровно в нуле и стали 0.77-0.90.
    """
    return [
        Span(start=start, end=end, token=text[start:end], kind=kind)
        for start, end, kind, _reason in cascade.find(criterion_id, text)
    ]


#: THE SWAP POINT. Rebinding this name is the entire job of replacing the weak detector
#: described in the module docstring — nothing else in this file, and nothing outside it,
#: needs to change. A replacement must honour the contract:
#:   * pure function of `(criterion_id, section_text)`, no I/O, no state;
#:   * every returned `Span` satisfies `0 <= start < end <= len(text)`;
#:   * spans sorted by `start`;
#:   * an empty list means "no abbreviations", never "could not decide".
FIND_ABBREVIATIONS: Callable[[str, str], list[Span]] = find_abbreviations_v2


def detect_abbreviations(criterion_id: str, text: str) -> list[Span]:
    """All abbreviations in one section, ordered by offset.

    The only route into the detection logic. Calls whatever `FIND_ABBREVIATIONS` points
    at and enforces the span contract, so a replacement that returns garbage offsets
    fails here loudly instead of producing a highlight over the wrong words.
    """
    spans = FIND_ABBREVIATIONS(criterion_id, text)
    for span in spans:
        if not 0 <= span.start < span.end <= len(text):
            raise ValueError(
                f"{FIND_ABBREVIATIONS!r} вернул span {(span.start, span.end)} "
                f"вне текста длиной {len(text)}"
            )
    return spans


def _text_of(protocol: ProtocolDoc, field_id: str) -> str:
    """One section's raw text. An absent key means "never filled in" — empty for us."""
    value: Any = (protocol.values or {}).get(field_id)
    return value if isinstance(value, str) else ""


def _code_of(dictionary: Dictionary, formulation: str) -> str:
    """The dictionary code whose `label` IS this formulation, character for character.

    Codes are recovered by label rather than hardcoded so that the canonical strings live
    in exactly one place — `data/dictionary.json`, generated from the customer's
    reference.xlsx. If a string here ever drifts from the reference, this raises instead
    of silently emitting a defect the scoring layer would then drop.
    """
    for definition in dictionary.defects:
        if definition.label == formulation:
            return definition.code
    raise KeyError(f"формулировки нет в словаре: {formulation!r}")


def _defect(
    dictionary: Dictionary,
    criterion_id: str,
    formulation: str,
    message: str,
    anchor: Anchor | None,
    data: Mapping[str, Any],
) -> Defect:
    """Assemble a `Defect`, taking criterion and severity from the dictionary definition.

    The id is derived from the content of the finding rather than from a counter, so
    re-analysing an unchanged protocol yields byte-identical ids — that keeps UI keys
    stable across the debounced re-analyses that fire while the doctor types.
    """
    code = _code_of(dictionary, formulation)
    definition = next(d for d in dictionary.defects if d.code == code)
    digest = hashlib.sha1(
        f"{TIER}|{code}|{criterion_id}|{message}".encode("utf-8")
    ).hexdigest()[:8]
    return Defect(
        id=f"l-{code.lower()}-{digest}",
        code=code,
        criterion_id=definition.criterion_id,
        severity=definition.severity,
        tier=TIER,
        message=message,
        anchor=anchor,
        data=dict(data),
    )


def detect(
    protocol: ProtocolDoc,
    dictionary: Dictionary,
    *,
    criteria: tuple[str, ...] = OWNED,
    is_absent: PresenceGate = blank_section,
) -> list[Defect]:
    """Abbreviation defects for every criterion this module owns.

    PRESENCE GATE — a hard invariant of the reference labelling, not a nicety. When a
    section is empty the reference records EXACTLY ONE defect for it, the presence one,
    and never a second: 319 of 319 cases, no exceptions. So every other detector must
    return nothing on an empty section, and this one asks the gate first. `is_absent` is
    injected rather than imported so that the presence port stays the single owner of
    that decision; see `blank_section` for why the default is not production-grade.
    """
    defects: list[Defect] = []

    for criterion_id in criteria:
        text = _text_of(protocol, criterion_id)
        if is_absent(criterion_id, text):
            continue

        spans = detect_abbreviations(criterion_id, text)
        if not spans:
            continue

        shown = ", ".join(
            f"«{span.token}.»" if span.kind == "точка" else f"«{span.token}»"
            for span in spans[:6]
        )
        tail = f" и ещё {len(spans) - 6}" if len(spans) > 6 else ""
        head = spans[0]

        defects.append(
            _defect(
                dictionary,
                criterion_id,
                ABBREV_DEFECT[criterion_id],
                message=(
                    f"слова обрезаны до основы, флексия потеряна: {shown}{tail}"
                    f" — всего {len(spans)}"
                ),
                # The anchor points at the FIRST abbreviation: one defect is raised per
                # section, not per token, so the highlight is an entry point into the
                # section rather than an exhaustive marking. The full list is in `data`.
                anchor=Anchor(
                    field_id=criterion_id,
                    start=head.start,
                    end=head.end,
                    quote=text[head.start : head.end],
                ),
                data={
                    "count": len(spans),
                    "tokens": [span.token for span in spans],
                    "kinds": sorted({span.kind for span in spans}),
                },
            )
        )

    return defects


__all__ = [
    "ABBREV_DEFECT",
    "CONSONANTS",
    "FIND_ABBREVIATIONS",
    "LEGIT",
    "OWNED",
    "STUMPS",
    "PresenceGate",
    "Span",
    "blank_section",
    "detect",
    "detect_abbreviations",
    "find_abbreviations",
]
