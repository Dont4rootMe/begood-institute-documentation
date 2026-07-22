"""Section-absence detection — the light tier's «раздел пуст» check, all seven criteria.

Ported verbatim (in behaviour) from `research/presence.py`. The detection logic below is
MEASURED; do not "improve" a stem list or a weight without re-running the comparison
harness, because every constant here was chosen against a labelled corpus and an
adversarial set, not by taste.

    from protocol_quality.light.presence import detect_absence, check

    v = detect_absence("examination", "Осмотр не проводился.")
    v.absent, v.confidence, v.reason
    # True, 0.66, 'раздел отрицает сам себя: есть заголовок и отказ, нет содержания'

    defects = check(protocol, dictionary)   # one Defect per empty section, at most seven

===============================================================================
HOW GOOD IS IT, HONESTLY
===============================================================================
On the shipped corpus this scores P=R=F1=1.000 — 319 true positives, zero errors — and
THAT NUMBER PROVES NOTHING. The corpus is DEGENERATE: in all 609 rows "absent" is
literally an empty cell, and there is not one section that is semantically empty while
being non-empty as a string. `text.strip() == ""` scores 1.000 on it too. The figure is
a regression guard, not a result, and it must never be shown to the customer as one.

The adversarial set (0.994) is worth just as little: it was written by agents in the same
context as the detectors, with the word lists open. That measures memory, not method.

The only honest figure in the project is `research/holdout_judge.py` — 30 probes written
AFTER every detector and mechanically checked for non-overlap. This module scores
F1=0.971 there (17 TP, 0 FP, 1 FN), and even that is PARTIALLY CONTAMINATED: the
`referral` signal was tuned on six of those probes. The uncontaminated generalisation
estimate is the pre-fix approach C: F1=0.759. Expect something in that neighbourhood on
a new clinic's data. The first real measurement arrives with expert feedback, not here.

===============================================================================
WHY THE MECHANICS ARE WHAT THEY ARE
===============================================================================
A WEIGHTED SUM, NOT A CASCADE OF RULES. This is the structural finding of the three-way
comparison in `research/`. Approaches A and B were hard gates — the decision hung on one
condition (a stem matched / an unknown token survived), so a single typo or one latin
lookalike inside a word broke the gate and the detector silently returned a false
negative. Here the verdict is a weighted sum of several weak independent clues, so when a
typo kills one clue the others still carry the total over the threshold: «Осмотр не
пороводился.» loses the stem `провод` but keeps the header echo, the negation and the
zero content count, and is still caught. That is exactly where C beat A and B on held-out
data (13 false negatives against 7). The margin is THIN — the rescued cases sit at
0.35-0.36 against a threshold of 0.30. Redundancy buys robustness; it does not guarantee
it.

NOT A LENGTH THRESHOLD. The corpus contains legitimately short FILLED sections: «На
изжога.» (10 chars), «Колоноскопия» (12), «Хронический гастрит.» (20). Any detector that
fails short text breaks these immediately. What is counted is informative TOKENS, and
even one of them drops the score hard.

AN UNKNOWN WORD COUNTS AS CONTENT. Taken from approach B, where it produced zero false
accusations across 51 real sections. The stub vocabulary is closed; a doctor's phrasing
is not, so the benefit of the doubt goes to the doctor. The price is known and steep:
the method is blind to a "stub made of ordinary words" (see LIMITATIONS below).

CLINICAL ANCHORS RELIEVE THE SCORE. A dosage, an ICD-10 code, a method abbreviation are
structures a stub does not counterfeit. «Омез 20 мг», «K29.3», «ОАК» are short but they
are prescriptions. The anchor is the main defence against a false positive, and a false
positive here costs up to 35 points and accuses a doctor, while a false negative costs
one missed defect.

THE ERROR ASYMMETRY IS BAKED INTO THE THRESHOLD. 0.30 was picked by cross-validation
(all 5 folds independently), but the corpus holds 1.000 across the whole interval
[0.25, 0.95] — i.e. the shipped data carries NO information for choosing a threshold. In
practice it was chosen by the adversarial set, which is a weak spot to revisit on real
data. `REVIEW_BAND` exists for the same reason: scores in [0.30, 0.55) are flagged
`needs_review` so a caller can route them to a human instead of quietly guessing.

===============================================================================
WHAT THIS DOES NOT CATCH — read before deployment
===============================================================================
1. AN AUTOFILLED EMR TEMPLATE. «Состояние удовлетворительное. Сознание ясное…» inserted
   by the system without examining the patient scores a maximum content count and gets
   0.000. That is precisely the semantic emptiness the project is about, and from a
   single cell it is unreachable IN PRINCIPLE — it needs verbatim repetition across one
   doctor's protocols, a signature `detect_absence` does not have.
2. DEFERRAL OUTWARDS. «Анализы сданы в другой лаборатории», «Диагноз см. в выписке». All
   three original approaches scored 0 of 6 on the judge's holdout. The `referral` signal
   below addresses it, but see the caveat at REFERRAL_MARKERS: it was tuned on those very
   examples and is therefore UNMEASURED.
3. A FOLLOW-UP VISIT. «Терапия без изменений», «жалобы прежние» — meaningful only against
   the previous protocol. Here it looks like a stub. The most expensive false-positive
   class, and this module cannot tell the difference.
4. THE «EMPTY vs POOR» LINE WAS DRAWN BY A DEVELOPER, NOT THE CUSTOMER. «Отказ от
   осмотра», «Диета», «Не требуется» are marked empty. Those are decisions by the doctor,
   not omissions. If the Ингосстрах expert rules otherwise, the LABELLING moves, not the
   threshold.
5. K29 SCOPE. The anchors (ЭГДС/ОАК/хеликобактер) are gastroenterological. Outside ICD-10
   K29, short legitimate sections from another speciality lose their FP protection.

===============================================================================
THE PRESENCE GATE
===============================================================================
Established invariant, 319/319 with no exceptions: when a section is empty the reference
labelling assigns EXACTLY ONE defect — the presence one — and no others. Every other
detector in the light tier must therefore return [] on an empty section, and the cheapest
correct way to ask is this module:

    from protocol_quality.light.presence import predict
    if predict(criterion_id, text):
        return []          # presence owns this section; say nothing about it

Dependencies: stdlib only. Deterministic, stateless, no I/O, no network.

BUDGET: `check()` measures 297 µs for a whole seven-section protocol (research: 746 µs —
see `_index_by_prefix` for the four behaviour-identical hot-path changes that bought
that). The light tier's allowance is 1000 µs for the WHOLE protocol and four more
detectors have to fit alongside this one, so presence already spends about a third of it.
Anyone adding work to `detect_absence` is spending a shared budget, not their own.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Mapping

from protocol_quality.anchors import make_anchor
from protocol_quality.contracts import Defect, Dictionary, ProtocolDoc, TierId

__all__ = [
    "AbsenceVerdict",
    "CRITERION_IDS",
    "CRITERION_LABELS",
    "FIELD_ID",
    "PRESENCE_DEFECT_CODES",
    "REVIEW_BAND",
    "check",
    "detect_absence",
    "predict",
    "run_on_values",
]

TIER: TierId = "light"

#: Criterion ids, in the dictionary's own order (descending weight).
CRITERION_IDS: tuple[str, ...] = (
    "medications",
    "main_diagnosis",
    "examination",
    "anamnesis",
    "lab",
    "instrumental",
    "complaints",
)

#: id -> the Russian label from the ТЗ. Kept here so `detect_absence` can be called with
#: EITHER identifier: product code passes `criterion.id`, while the research harness and
#: its 420-protocol comparison pass the label. One alias table, no drift.
CRITERION_LABELS: dict[str, str] = {
    "medications": "Лекарственные средства",
    "main_diagnosis": "Основной диагноз",
    "examination": "Осмотр",
    "anamnesis": "Анамнез текущего заболевания",
    "lab": "Лабораторные исследования",
    "instrumental": "Инструментальные исследования",
    "complaints": "Жалобы",
}

_CRITERION_BY_LABEL: dict[str, str] = {v: k for k, v in CRITERION_LABELS.items()}

#: criterion id -> form field id. Identity today, because `data/form_schema.json` names
#: every textarea after its criterion. It is spelled out anyway: this is the single
#: coupling point between the engine and the form, and when the form renames a field the
#: fix belongs in one dict, not scattered across seven lookups.
FIELD_ID: dict[str, str] = {c: c for c in CRITERION_IDS}

#: criterion id -> the dictionary code whose formulation means "this section is empty".
#:
#: This mapping cannot be derived. Which of the 64 closed formulations counts as
#: "absent" is a reading of the customer's справочник (all seven happen to be красный,
#: but so are six others), so it is stated explicitly and verified against the passed
#: dictionary at call time. The WORDING is never written here — `check` reads
#: `DefectDef.label` from `dictionary.json`, so «Осмотр: Осмотр не проведен.» has exactly
#: one home in the codebase.
PRESENCE_DEFECT_CODES: dict[str, str] = {
    "complaints": "D58",       # Жалобы: Не собраны жалобы.
    "anamnesis": "D41",        # Анамнез текущего заболевания: Не собран анамнез …
    "examination": "D34",      # Осмотр: Осмотр не проведен.
    "main_diagnosis": "D09",   # Основной диагноз: Основной диагноз не установлен.
    "lab": "D48",              # Лабораторные исследования: Не назначены необходимые …
    "instrumental": "D53",     # Инструментальные исследования: Не назначены необходимые …
    "medications": "D11",      # Лекарственные средства: Не назначена терапия.
}

# =============================================================================
# 1. NORMALISATION
# =============================================================================

#: Invisible characters that survive .strip(). The naive detector breaks here: a BOM in
#: the medications section makes `not "﻿".strip()` False, i.e. "section is filled",
#: and the doctor keeps all 35 points for an empty prescription.
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­᠎‎‏"), None)

#: Latin letters indistinguishable from Cyrillic. EMR copy-paste and Word layout hand us
#: «Диагноз не устaновлен» with a latin "a" — invisible to the eye, and startswith() on
#: the stem «установл» no longer fires.
#: APPLIED TO MIXED TOKENS ONLY: otherwise pure-latin «na», «n/a», «pylori» would turn
#: into Cyrillic noise and lose their meaning.
_HOMOGLYPH = str.maketrans("acepxyokbmhtACEPXYOKBMHT", "асерхуоквмнтАСЕРХУОКВМНТ")
_CYR = re.compile(r"[а-яё]")
_LAT = re.compile(r"[a-z]")

_LETTER = re.compile(r"[а-яёa-z]", re.IGNORECASE)
_TOKEN = re.compile(r"[а-яёa-z]+|\d+", re.IGNORECASE)
_TRIM = " \t\n.,;:!?-—–_*/\\"


#: Membership test for the invisible set, so `normalize` can skip the (allocating,
#: per-character) `str.translate` on the overwhelming majority of texts that contain none.
_INVISIBLE_RE = re.compile("[" + "".join(map(chr, _INVISIBLE)) + "]")


def normalize(text: str) -> str:
    """NFKC plus invisible-character removal. NFKC also turns NBSP into a plain space."""
    text = unicodedata.normalize("NFKC", text)
    if _INVISIBLE_RE.search(text):
        text = text.translate(_INVISIBLE)
    return text.strip()


def _defuse_homoglyphs(token: str) -> str:
    """Fold a mixed Cyrillic/latin token to Cyrillic. Pure tokens are left alone."""
    # An all-ASCII token holds no Cyrillic, so it cannot be mixed — and the latin test
    # runs first for the rest because a real protocol is overwhelmingly pure Cyrillic and
    # that ordering settles those in one scan instead of two. `and` is commutative; the
    # result is the research module's, character for character.
    if token.isascii():
        return token
    if _LAT.search(token) and _CYR.search(token):
        return token.translate(_HOMOGLYPH)
    return token


def tokens(text: str) -> list[str]:
    return [_defuse_homoglyphs(t) for t in _TOKEN.findall(text.lower())]


# =============================================================================
# 2. VOCABULARIES
# =============================================================================

#: Function words only: not informative, but not evidence of emptiness either.
#: PREPOSITIONS BELONG HERE AND NOT IN STUB_EXACT. «на» once sat among the stubs (it came
#: out of parsing «n/a») and it cost the section «На изжога.» half its margin.
STOPWORDS = frozenset("""
а в во и или к ко на над о об от по при про с со у за из до для перед через
он она оно они его ее её их им ему ей мы вы я нам вам них
как что чем чтобы если когда где так тоже также только уже ещё еще
был была было были быть будет будут есть
мг мл г мкг ме мм см кг раз раза разы шт
выше ниже далее там тут здесь
это эта эти этот том той тот те та то
""".split())

#: Exact forms. Prefix growth is dangerous for these: «не» would swallow «неуточненный»,
#: «без» would swallow «безболезненный». Whole-token match only.
STUB_EXACT = frozenset("""
не нет нету ни без бес н д б о нд бо na n a см смотри у
""".split())

#: Stems matched against the start of a token.
#: EVERY STEM IS A VERB/NOUN OF NON-COMPLETION, never a medical word. The distinction is
#: load-bearing: a medical word IS content even under negation («отёков нет» is the
#: result of an examination, not an absent one).
STUB_STEMS: tuple[str, ...] = (
    "проводил", "проведен", "проведён", "проводит", "провод",
    "назначал", "назначен", "назначени",
    "установл", "устанавл",
    "предъявл",
    "требу",
    "показан",
    "собран", "собира", "сбира",
    "заполн",
    "особенност",
    "отсутств",
    "отказ",
    "уточн",
    "неясен", "неясн", "неизвест", "непонят",
    "предоставл", "информаци",
    "данны",
    "раздел",
    "сдава",
    "изменени",
    "примен",
    "выполн",
    "обследован",
)

#: A whole text reduced to one of these is a stub, no argument.
STUB_PHRASES = frozenset([
    "", "нет", "н/д", "нд", "б/о", "бо", "б/п", "n/a", "na", "nil", "none",
    "0", "?", "???", "нет данных", "данных нет", "не указано", "не заполнено",
    "без особенностей", "отсутствует", "отсутствуют", "прочерк", "пусто",
    "требует уточнения", "уточняется", "уточнить", "н/у", "ну",
])

#: Header echo: words of the section name and direct synonyms. Taken from the CRITERION
#: NAMES fixed by the ТЗ, not from examples. An echo token carries no information:
#: «Лабораторные исследования не назначены» is a header plus a refusal and nothing else.
#: Keyed by criterion id, so a change of display label cannot silently break detection.
ECHO_STEMS: dict[str, tuple[str, ...]] = {
    "medications": ("терапи", "лечени", "лекарствен", "медикаментозн",
                    "препарат", "средств"),
    "main_diagnosis": ("диагноз", "основн"),
    "examination": ("осмотр", "статус", "объективн"),
    "anamnesis": ("анамнез", "слов"),
    "lab": ("лаборатор", "исследован", "анализ"),
    "instrumental": ("инструментальн", "исследован", "обследован"),
    "complaints": ("жалоб", "предъявл"),
}

#: Stubs that are empty only for a particular criterion. «Диета» is a meaningful medical
#: recommendation, but under «Лекарственные средства» there is no drug in the section.
#: THIS LINE NEEDS TO BE SHOWN TO THE CUSTOMER SEPARATELY: the reading is arguable.
CRITERION_STUBS: dict[str, frozenset[str]] = {
    "medications": frozenset({"диета", "режим", "наблюдение", "немедикаментозно"}),
}

_NEGATION = re.compile(
    r"(?<![а-яё])(?:не|нет|без|ни)(?![а-яё])|отриц|отказ|отсутств", re.IGNORECASE
)

#: Merged negation: «неназначена», «непроведен». Separate from _NEGATION because that one
#: carries a (?![а-яё]) boundary which protects «неуточненный» and «неприятный» from being
#: split. Here «не» is stripped ONLY when the remainder is a known non-completion stem.
_MERGED_NEG = re.compile(r"^не(" + "|".join(sorted(STUB_STEMS, key=len, reverse=True)) + r")")

#: Clinical evidence: a structure a stub does not counterfeit. A dose, a regimen, an
#: ICD-10 code, a method abbreviation. Any one of them argues the section is filled even
#: when there are few words. THE MAIN DEFENCE AGAINST FALSELY ACCUSING A DOCTOR.
_ANCHORS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\d+\s*(?:мг|мл|мкг|ме|г|таб|табл|саше|капс|кап|ед)\b", re.IGNORECASE),
    re.compile(r"\d+\s*р(?:аз)?[а-я]*\s*[в/]\s*(?:д|сут|день)", re.IGNORECASE),
    re.compile(r"(?<![а-яёa-z])[A-ZА-Я]\d{2}(?:\.\d)?(?![а-яёa-z\d])"),
    re.compile(
        r"(?<![а-яёa-z])(?:эгдс|фгдс|фгс|оак|оам|узи|обп|мскт|кт|мрт|экг|удт|"
        r"колоноскопи|ирригоскопи|биопси|гистологи|хеликобакт|pylori|нр|h\.?\s*p)",
        re.IGNORECASE,
    ),
)

#: DEFERRAL OUTWARDS — the section is closed by a reference to something outside the
#: protocol.
#:
#: THE HONEST CAVEAT, WITHOUT WHICH THIS BLOCK MUST NOT BE READ. The class was discovered
#: by the judge's holdout, where ALL THREE original approaches scored 0 of 6. But the
#: markers below were written AFTERWARDS and FROM THOSE SAME six examples. Their quality
#: therefore CANNOT be considered measured — this is exactly the fitting-to-the-test the
#: research report criticises elsewhere. The block ships because the class is real and was
#: confirmed independently (the author of approach B named it as a blind spot earlier, on
#: different wordings), but «6 of 6» must NOT be counted after adding it. The real test is
#: the customer's data.
REFERRAL_MARKERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"по\s+месту\s+жительств", re.IGNORECASE),
    re.compile(r"в?\s*друг(?:ой|ом|ого)\s+(?:лпу|учрежден|больниц|поликлиник|лаборатор|врач)",
               re.IGNORECASE),
    re.compile(r"друг(?:ой|ого)\s+врач", re.IGNORECASE),
    re.compile(r"(?:в|из)\s+(?:выписк|амбулаторн\w*\s+карт|карт[ае])", re.IGNORECASE),
    re.compile(r"на\s+рук[аи]", re.IGNORECASE),
    re.compile(r"(?<![а-яё])амбулаторно(?![а-яё])", re.IGNORECASE),
    re.compile(r"согласно\s+(?:клиническим\s+)?рекомендац", re.IGNORECASE),
)

# =============================================================================
# 3. THE SCALE
# =============================================================================

#: The weights were set by hand and are NOT probabilistically calibrated: there is no
#: graded labelling, only binary. This is an ordering, not a probability. Reading
#: «confidence 0.55» as «55% sure» is WRONG; the correct reading is "above this mark we
#: have not seen a single filled section on any of our sets".
WEIGHTS: dict[str, float] = {
    "no_content": 0.50,
    "stub_ratio": 0.20,
    "self_neg": 0.20,
    "neg_exh": 0.15,
    "referral": 0.15,
    "echo": 0.05,
}
ANCHOR_RELIEF = 0.45
#: Score floor for a deferral outwards. 0.45 sits INSIDE the review band [0.30, 0.55):
#: the class is real, but new and unverified, so it goes to a human.
REFERRAL_FLOOR = 0.45

#: How much "emptiness" a given number of informative tokens is worth. Not length — count.
_CONTENT_CURVE: dict[int, float] = {0: 1.0, 1: 0.30, 2: 0.10}

DEFAULT_THRESHOLD = 0.30
#: The middle zone: a caller can flag the case for an expert instead of silently erring in
#: one direction. The whole reason the verdict is a scale rather than a boolean.
REVIEW_BAND: tuple[float, float] = (0.30, 0.55)

#: Human-readable justification per signal. This reaches the expert in the UI, so the
#: wording is short and jargon-free — a verdict has to be arguable. Russian, verbatim from
#: research: these are user-facing strings, not identifiers.
_REASON: dict[str, str] = {
    "blank": "ячейка пуста",
    "no_letters": "в разделе нет ни одной буквы",
    "stub_phrase": "весь раздел — стандартная заглушка",
    "criterion_stub": "по этому критерию содержание отсутствует",
    "self_neg": "раздел отрицает сам себя: есть заголовок и отказ, нет содержания",
    "neg_exh": "отрицание исчерпывает раздел: нет того, к чему оно относится",
    "no_content": "информативных слов почти нет",
    "referral": "раздел переадресован наружу, собственного содержания нет",
    "stub_ratio": "большая часть слов — служебные отметки о незаполненности",
    "echo": "текст повторяет название раздела и не добавляет ничего",
}

#: Order in which an explanation is chosen: most specific first, most general last.
#: `no_content` is last on purpose — it is true almost always and therefore useless as a
#: justification in front of a doctor.
_REASON_PRIORITY: tuple[str, ...] = (
    "self_neg", "referral", "neg_exh", "stub_ratio", "echo", "no_content",
)


@dataclass(frozen=True)
class AbsenceVerdict:
    """The decision about one section.

    absent       — whether the criterion's presence defect fires.
    confidence   — emptiness score in [0,1]. AN ORDINAL QUANTITY, NOT A PROBABILITY.
    reason       — a short Russian phrase for the expert: why it was decided this way.
    needs_review — score in the arguable band [0.30, 0.55): do not decide silently.
    signals      — the score broken down by clue, for arguing about a borderline case.
    """

    absent: bool
    confidence: float
    reason: str
    needs_review: bool = False
    signals: dict[str, float] = field(default_factory=dict)


def _index_by_prefix(stems: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Group stems by their first two characters, for `_has_stem`.

    The research version asks `any(token.startswith(stem) for stem in STUB_STEMS)` — 33
    stems per token, and profiling put that single line at 70% of the module's runtime
    (5.7M `startswith` calls over the corpus). A stem can only match when its first two
    characters match, and every stem here is at least four characters long, so bucketing
    by `stem[:2]` is exactly equivalent and cuts the comparisons to one or two.

    This is one of FOUR hot-path changes against `research/presence.py`, and they are the
    only differences in the detection logic — all four are arithmetic, none is judgement:
      1. this prefix index instead of a linear scan of the stem tuple;
      2. a `startswith("не")` guard before the 33-branch `_MERGED_NEG` alternation;
      3. an `isascii()` short circuit and a reordered `and` in `_defuse_homoglyphs`;
      4. `normalize` skipping `str.translate` when no invisible character is present.
    Together: 106 -> 42 µs per section, 746 -> 297 µs for a whole seven-section protocol.
    Verified verdict-for-verdict against research on
    all 2940 corpus sections plus both probe sets — identical `absent`, `confidence`,
    `reason`, `needs_review` and `signals`, zero divergences. Anything beyond these four
    lines is a behaviour change and needs the comparison harness re-run.

    It matters because the light tier's budget is 1 ms for the WHOLE protocol and there
    are four more detectors to fit alongside this one.
    """
    index: dict[str, list[str]] = {}
    for stem in stems:
        index.setdefault(stem[:2], []).append(stem)
    return {prefix: tuple(group) for prefix, group in index.items()}


_STUB_STEM_INDEX = _index_by_prefix(STUB_STEMS)
_ECHO_STEM_INDEX = {cid: _index_by_prefix(stems) for cid, stems in ECHO_STEMS.items()}
#: «отрицает» / «отказывается» at the head of a section — used by the neg_exh clue only.
_DENIAL_STEM_INDEX = _index_by_prefix(("отриц", "отказ"))


def _has_stem(token: str, index: dict[str, tuple[str, ...]]) -> bool:
    for stem in index.get(token[:2], ()):
        if token.startswith(stem):
            return True
    return False


def _resolve_criterion(criterion: str) -> str:
    """Accept either the criterion id («examination») or its Russian label («Осмотр»).

    Two callers with two natural vocabularies: product code holds `Criterion.id`, while
    the research harness and the labelled dataset speak in labels. Resolving both here
    keeps the port measurable against `research/presence.py` line for line.
    """
    if criterion in ECHO_STEMS:
        return criterion
    resolved = _CRITERION_BY_LABEL.get(criterion)
    if resolved is None:
        raise KeyError(f"неизвестный критерий: {criterion!r}")
    return resolved


def detect_absence(
    criterion: str, text: str, threshold: float = DEFAULT_THRESHOLD
) -> AbsenceVerdict:
    """Decide whether the `criterion` section holding `text` is empty.

    Deterministic, stateless, no I/O, no third-party dependencies. The order of the stages
    matters: what can be settled for certain (blank cell, no letters, exact stub) is
    settled first, and only then does the weighted sum of clues run.
    """
    criterion = _resolve_criterion(criterion)
    clean = normalize(text)

    # --- Stage 1: settled without linguistics, and settled for certain ----------------
    if not clean:
        return AbsenceVerdict(True, 1.0, _REASON["blank"], False, {"blank": 1.0})
    if not _LETTER.search(clean):
        return AbsenceVerdict(True, 1.0, _REASON["no_letters"], False, {"no_letters": 1.0})

    bare = clean.lower().strip(_TRIM)
    if bare in STUB_PHRASES:
        return AbsenceVerdict(True, 1.0, _REASON["stub_phrase"], False, {"stub_phrase": 1.0})
    if bare in CRITERION_STUBS.get(criterion, frozenset()):
        return AbsenceVerdict(
            True, 0.90, _REASON["criterion_stub"], True, {"criterion_stub": 1.0}
        )

    # --- Stage 2: token analysis ------------------------------------------------------
    lowered = clean.lower()
    toks = tokens(clean)
    echo_stems = _ECHO_STEM_INDEX[criterion]

    stub_hits = echo_hits = informative = 0
    merged_negation = False
    for token in toks:
        # `startswith` guard before the regex: _MERGED_NEG is a 33-branch alternation and
        # it cannot match a token that does not begin with «не». Same outcome, ~20x fewer
        # regex calls.
        if token.startswith("не") and _MERGED_NEG.match(token):
            merged_negation = True
            stub_hits += 1
            continue
        if token in STUB_EXACT or _has_stem(token, _STUB_STEM_INDEX):
            stub_hits += 1
        elif _has_stem(token, echo_stems):
            echo_hits += 1
        elif len(token) > 1 and not token.isdigit() and token not in STOPWORDS:
            informative += 1

    anchor = any(pattern.search(clean) for pattern in _ANCHORS)
    negated = bool(_NEGATION.search(lowered)) or merged_negation
    head = toks[:3]

    # --- Stage 3: the clues -----------------------------------------------------------
    parts: dict[str, float] = {}
    parts["no_content"] = _CONTENT_CURVE.get(informative, 0.0)
    parts["stub_ratio"] = stub_hits / len(toks) if toks else 0.0
    parts["echo"] = echo_hits / len(toks) if toks else 0.0

    # Exhaustive negation: there is a negation and no content for it to be about.
    # «Не проводился» against «Отёков нет. Живот мягкий».
    if negated and informative == 0:
        parts["neg_exh"] = 1.0
    elif negated and informative <= 1 and any(
        t in STUB_EXACT or _has_stem(t, _DENIAL_STEM_INDEX) for t in head
    ):
        parts["neg_exh"] = 0.5

    # Self-negation: the section negates its own header with a verb of non-completion.
    # The one clue that separates «терапия не назначена» from «Эрадикация не проводится
    # (НР отр.), назначен Ребагит 100 мг».
    if echo_hits and negated and stub_hits and not anchor:
        parts["self_neg"] = 1.0

    # Redirection inside the protocol («см. анамнез») and outside it («по месту
    # жительства»). A clinical anchor clears the suspicion: «ЭГДС амбулаторно 12.03» is a
    # prescription, not a deferral.
    if head and head[0] in ("см", "смотри"):
        parts["referral"] = 1.0
    elif not anchor and any(m.search(lowered) for m in REFERRAL_MARKERS):
        parts["referral"] = 1.0

    score = sum(WEIGHTS[name] * value for name, value in parts.items() if name in WEIGHTS)
    if anchor:
        score -= ANCHOR_RELIEF

    # DEFERRAL OUTWARDS IS A STRUCTURAL CLUE, NOT A WEAK HINT, so it raises the FLOOR of
    # the score rather than adding weight. Reason: such a line is built from perfectly
    # ordinary words («в другой лаборатории», «в амбулаторной карте»), so the content
    # counter reads it as full and every other clue stays silent — which is precisely the
    # blind spot where all three original approaches scored 0 of 6. A +0.15 bonus does not
    # cure it: measured, the score came out at 0.16-0.27 against a threshold of 0.30.
    # THE FLOOR IS CHOSEN TO LAND IN THE REVIEW BAND, NOT IN "DEFINITELY EMPTY":
    # «Осмотрен заведующим отделением» really is a section without content, but asserting
    # that silently and docking the doctor 11 points is not acceptable. The class is new
    # and unverified on other data, so it must go to a human, not into an automatic
    # verdict.
    if parts.get("referral") and not anchor:
        score = max(score, REFERRAL_FLOOR)

    score = max(0.0, min(1.0, score))

    # --- Stage 4: the justification ---------------------------------------------------
    absent = score >= threshold
    if absent:
        # The explanation is chosen BY WHAT IS INFORMATIVE TO THE EXPERT, not by the
        # weight of the signal. Weight reflects contribution to the decision, but the
        # heaviest signal is the most generic one: `no_content` («информативных слов почти
        # нет») weighs 0.50 and would therefore win almost always, while telling the
        # expert NOTHING. Structural clues weigh less, yet they are what explains the
        # verdict and makes it arguable: "the section negates itself" is an argument,
        # "few words" is a brush-off.
        reason = next(
            (_REASON[k] for k in _REASON_PRIORITY if parts.get(k)),
            "признаков содержания не найдено",
        )
    elif anchor:
        reason = "есть клиническая улика: дозировка, код МКБ или метод исследования"
    elif informative:
        reason = f"в разделе есть содержание: информативных слов — {informative}"
    else:
        reason = "признаков пустоты недостаточно"

    return AbsenceVerdict(
        absent=absent,
        confidence=round(score, 3),
        reason=reason,
        needs_review=REVIEW_BAND[0] <= score < REVIEW_BAND[1],
        signals={k: round(v, 3) for k, v in parts.items()},
    )


def predict(criterion: str, text: str, protocol: Any = None) -> bool:
    """Boolean shorthand — and THE GATE other light-tier detectors must consult.

    `protocol` IS IGNORED DELIBERATELY: the decision is made from a single cell. That is
    exactly what makes the module blind to follow-up visits («терапия без изменений») and
    to autofilled EMR templates — see the limitations block in the module docstring. The
    parameter exists so the signature matches the research harness and stays measurable.
    """
    return detect_absence(criterion, text).absent


# =============================================================================
# 4. PRODUCT BOUNDARY
# =============================================================================


def _text_of(values: Mapping[str, Any], field_id: str) -> str:
    """The raw string in a scalar field, or "" when absent or not a string.

    An absent key means "never filled in" and is equivalent to empty — the same reading
    `ProtocolDoc.values` documents.
    """
    value = values.get(field_id)
    return value if isinstance(value, str) else ""


def _defect(
    dictionary: Dictionary,
    criterion_id: str,
    verdict: AbsenceVerdict,
    field_id: str,
    raw: str,
) -> Defect:
    """Turn one absence verdict into a dictionary-backed `Defect`.

    `severity` and the wording come from the `DefectDef`, never from this module: the
    dictionary is CLOSED, and one fact lives in one place. An unknown code raises
    `KeyError`, which is a bug in `PRESENCE_DEFECT_CODES` and must be visible in the
    engine log rather than reported as an invented finding.

    The id is derived from the content of the finding rather than a counter, so
    re-analysing an unchanged protocol yields byte-identical ids and the UI's chips keep
    their React keys across the debounced re-runs that fire while the doctor types.
    """
    code = PRESENCE_DEFECT_CODES[criterion_id]
    definition = next((d for d in dictionary.defects if d.code == code), None)
    if definition is None:
        raise KeyError(f"Код дефекта «{code}» отсутствует в словаре")

    # An anchor only when there is something to highlight. A blank field has no fragment,
    # and pointing at offset 0 would paint the highlight over the wrong thing — but a stub
    # («не проводился», «б/о») is real text the expert should see quoted, so it gets one.
    # `make_anchor` computes the offsets against the real string, so quote == raw[s:e]
    # holds by construction.
    anchor = make_anchor(values={field_id: raw}, path=field_id, needle=raw.strip())

    digest = hashlib.sha1(f"{TIER}|{code}|{criterion_id}".encode("utf-8")).hexdigest()[:8]

    return Defect(
        id=f"l-{code.lower()}-{digest}",
        code=code,
        criterion_id=definition.criterion_id,
        severity=definition.severity,
        tier=TIER,
        # VERBATIM from the dictionary. §6 of the ТЗ prints the closed formulation
        # character for character; the analysis-specific colour goes into `data`, where it
        # can inform the UI without ever reaching that array.
        message=definition.label,
        anchor=anchor,
        data={
            "field": field_id,
            "confidence": verdict.confidence,
            "reason": verdict.reason,
            "needs_review": verdict.needs_review,
            "signals": verdict.signals,
        },
    )


def run_on_values(values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
    """`check` against a bare values mapping — the shape the light engine hands its checks.

    Iteration follows `dictionary.criteria` rather than this module's own tuple, so a
    criterion the dictionary drops disappears from the output without a code change,
    and one it adds is skipped loudly-by-absence instead of crashing.
    """
    defects: list[Defect] = []
    for criterion in dictionary.criteria:
        if criterion.id not in PRESENCE_DEFECT_CODES or criterion.id not in ECHO_STEMS:
            continue
        field_id = FIELD_ID.get(criterion.id, criterion.id)
        raw = _text_of(values, field_id)
        verdict = detect_absence(criterion.id, raw)
        if not verdict.absent:
            continue
        defects.append(_defect(dictionary, criterion.id, verdict, field_id, raw))
    return defects


def check(protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
    """Every empty section of `protocol`, as dictionary-backed defects — at most seven.

    One defect per empty section and nothing else: that is the invariant the reference
    labelling holds 319 times out of 319. Neither argument is mutated.
    """
    return run_on_values(protocol.values or {}, dictionary)
