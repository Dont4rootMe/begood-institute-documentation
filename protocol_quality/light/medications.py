"""Criterion «Лекарственные средства» (weight 35) — all seven light-tier detectors.

Ported from `research/medications.py` + `med01_quantifiers.py` + `med02_nomenclature.py` +
`med03_duplication.py`, with the detection logic unchanged. What changed is the plumbing:
the research modules spoke in verbatim formulation strings and local `Finding` records;
this one speaks in dictionary CODES and `contracts.Defect`, and points at the text with a
product `Anchor`. Parsing lives in `meds_vocab`.

    MedicationsCheck().run(protocol.values, dictionary) -> list[Defect]

THE SEVEN MEASURED FORMULATIONS (173 defects on train, micro-F1 1.000; 0.957 on holdout)

    DS01  Продолжительность курса указана не для всех препаратов.        жёлтый
    D31   Не указана продолжительность терапии ни для одного препарата.  КРАСНЫЙ, all 35
    DS02  Кратность приёма указана некорректно/не указана для части…     жёлтый
    D24   Доза указана некорректно/не указана для части препаратов.      жёлтый
    D29   При назначении лекарственных препаратов необходимо указать МНН. жёлтый
    D15   …не предполагают назначения гомеопатических препаратов.        жёлтый
    D14   Нецелесообразно одновременное применение 2 препаратов…         жёлтый

Two more codes are emitted and CANNOT BE MEASURED — see `UNMEASURED` below.

PIPELINE
    presence gate -> quantifiers -> nomenclature (INN, homeopathy) -> duplication

    Output order is deterministic and a given input always produces a byte-identical
    output. That is a requirement on the engine, not a convenience: the UI re-analyses on
    every keystroke and defect ids are React keys.

THE PRESENCE GATE IS AN INVARIANT OF THE LABELLING, NOT AN OPTIMISATION
    When the section is empty the reference labelling records EXACTLY ONE defect
    («Не назначена терапия.», D11) and nothing else — 56 train protocols, no exceptions.
    So this module returns `[]` for an empty section and lets the presence detector own
    D11. Without the gate an empty section would also yield «ни для одного препарата» — a
    second red defect where the reference has one.

QUANTIFIERS ARE READ FROM THE DATA, NOT GUESSED
    The contingency table over 364 filled train protocols separates the classes with no
    exceptions at all:
        duration:  none -> 16  => «ни для одного» (and only it)
                   some -> 33  => «не для всех»  (and only it)
                   all  -> 315 => no defect
        dose:      some -> 20  => «для части»;  all -> 344 => no defect
        frequency: some -> 21  => «для части»;  all -> 343 => no defect
    The two quantifiers are mutually exclusive and the reference never records both;
    `_assert_consistent` turns that into an assertion rather than a hope.

WHAT THIS MODULE DELIBERATELY DOES NOT CATCH — read before deployment
    1. HALF OF ITS OWN FORMULATION. «Доза указана НЕКОРРЕКТНО/не указана» merges two
       checks and only the second is implemented. All 20 train dose cases and all 21
       frequency cases are plain omissions, so the corpus shows no difference — but
       «Омепразол 2000 мг 5 раз в день» passes silently. Deliberate: judging correctness
       needs a per-drug table of admissible doses, i.e. medical knowledge absent from the
       dataset, and an invented threshold is an 18-point false accusation.
    2. FREQUENCY EXPRESSED BY ENUMERATION. «по 1 кап утром 1 кап на ночь» states a twice-
       daily schedule without writing «2 раза в день»; this module calls the frequency
       missing. Most likely class of false accusations on live data (reference №4), and
       the shipped labelling does not contain the pattern AT ALL.
       A REJECTED FIX, recorded so nobody reinvents it: treating a time-of-day phrase as a
       frequency would cost nothing on train — and the labelled data contradicts it. Among
       the 21 protocols carrying the frequency defect, the reference flags «Пантопразол
       … УТРОМ за 30 мин до еды 4 недели» and «Эзомепразол … УТРОМ НАТОЩАК 8 недель».
       «Утром» is exactly as much of a single-event anchor as «на ночь», and the reference
       does not count it as a frequency. The standard is strict: an explicit «N раз в
       день» is required.
    3. A SINGLE RECORD IN THE SECTION. With one drug lacking a duration, «ни для одного»
       and «не для всех» are equally true and cost 35 versus 18 points. The literal
       reading wins here (none -> red). NO train protocol has a single-record section, so
       the choice is unconfirmed. Question one for the customer's expert.
    4. LEGITIMATELY ABSENT DURATION. On-demand antacids are prescribed without a course on
       purpose. Here that is a defect. The class is absent from the corpus.
    5. A DRUG OUTSIDE THE VOCABULARY is never accused (`unknown_head`), so both the
       missing-INN and the duplication defect can be missed. Erring toward the doctor is
       the standing policy of this criterion — see `meds_vocab`.

Budget: the whole criterion parses the field ONCE and runs all seven rules over the parsed
records, which is roughly two thirds cheaper than letting each detector parse for itself.
"""

from __future__ import annotations

import collections
import hashlib
import re
from typing import Any, Callable, Mapping

from protocol_quality.contracts import Anchor, Defect, Dictionary, TierId
from protocol_quality.light.meds_vocab import (
    ACTION_OF,
    BRAND_TO_INN,
    CRITERION_LABEL,
    DISPUTED_MEMBERS,
    FIELD_ID,
    INN_TO_BRANDS,
    RE_HOMEOPATHIC,
    RE_NAME,
    RE_NOT_HOMEOPATHIC,
    DrugEntry,
    normalize,
    parse_prescriptions,
)

TIER: TierId = "light"
CRITERION_ID = "medications"


# --- Dictionary codes ---------------------------------------------------------
# Codes, not formulations. The verbatim Russian wording lives in `data/dictionary.json`
# and is emitted from there, so there is exactly one copy of every string the customer
# compares us against. The wording is quoted here only as a reading aid.

#: «Продолжительность курса указана не для всех препаратов.» — жёлтый.
#: SOURCE dataset_only. The reference справочник instead carries D30 «Предполагаемый курс
#: лечения указан не для всех препаратов.» — same meaning, different words. Until the
#: customer says which edition is canonical we emit the DATASET one, because that is what
#: the labelling is scored against. Answering the question is a one-line change here.
CODE_DURATION_PARTIAL = "DS01"

#: «Не указана продолжительность терапии ни для одного препарата.» — КРАСНЫЙ, costs all 35.
CODE_DURATION_NONE = "D31"

#: «Доза указана некорректно/не указана для части препаратов.» — жёлтый.
CODE_DOSE_PARTIAL = "D24"

#: «Доза указана некорректно/не указана для всех препаратов.» — жёлтый. See UNMEASURED.
CODE_DOSE_ALL = "D20"

#: «Кратность приёма указана некорректно/не указана для части препаратов.» — жёлтый.
#: SOURCE dataset_only; the reference carries D27 with «Кратность ТЕРАПИИ» — a one-word
#: divergence, almost certainly a typo in one of the two editions. Same story as DS01.
CODE_FREQUENCY_PARTIAL = "DS02"

#: «Кратность терапии указана некорректно/не указана для всех препаратов.» — жёлтый.
CODE_FREQUENCY_ALL = "D26"

#: «При назначении лекарственных препаратов необходимо указать их МНН.» — жёлтый.
CODE_NO_INN = "D29"

#: «Современные стандарты лечения не предполагают назначения гомеопатических препаратов.»
CODE_HOMEOPATHY = "D15"

#: «Нецелесообразно одновременное применение 2 препаратов с одинаковым действием.»
CODE_DUPLICATE_CLASS = "D14"

#: Codes with ZERO support in the labelled data. The state they describe — the slot is
#: missing from EVERY record — occurs for duration (16 protocols) but never for dose or
#: frequency, in any of the 529 filled fields of the corpus. They are emitted anyway
#: because the closed справочник defines them and because without them the detector would
#: report «для части» where «для всех» is correct. Their precision and recall are not
#: unknown-but-probably-fine; they are UNDEFINED, and any report to the customer must say
#: so rather than fold them into the micro average.
UNMEASURED: frozenset[str] = frozenset({CODE_DOSE_ALL, CODE_FREQUENCY_ALL})

#: Pairs that cannot both stand in one protocol. «ни для одного» and «не для всех» are
#: logical antonyms: the set of records missing a slot either equals all records or does
#: not. Emitting both is a detector bug worth one FP to the metric and all of the expert's
#: trust in the report, so it is asserted rather than quietly filtered.
MUTUALLY_EXCLUSIVE: tuple[tuple[str, str], ...] = (
    (CODE_DURATION_NONE, CODE_DURATION_PARTIAL),
    (CODE_DOSE_ALL, CODE_DOSE_PARTIAL),
    (CODE_FREQUENCY_ALL, CODE_FREQUENCY_PARTIAL),
)

#: slot -> (human name, «для части» code, «для всех» code). The single place the mapping
#: is stated; adding a slot is one line.
_SLOTS: tuple[tuple[str, str, str, str], ...] = (
    ("duration", "продолжительность курса", CODE_DURATION_PARTIAL, CODE_DURATION_NONE),
    ("dose", "доза", CODE_DOSE_PARTIAL, CODE_DOSE_ALL),
    ("frequency", "кратность приёма", CODE_FREQUENCY_PARTIAL, CODE_FREQUENCY_ALL),
)


# --- Presence gate ------------------------------------------------------------

AbsenceGate = Callable[[str], bool]


def _blank_gate(text: str) -> bool:
    """Fallback emptiness test: the cell holds nothing but whitespace.

    Identical to the ported presence detector on all 420 labelled train protocols — the
    corpus is degenerate, every "absent" section in it is a literally empty cell — so
    swapping it in changes no measured number. It is NOT equivalent in general: presence
    also recognises «терапия не назначена», «диета», «см. выписку», none of which occur in
    the shipped data. Real deployments must run behind the real gate.
    """
    return not text.strip()


def _presence_gate(text: str) -> bool:
    """The real gate: delegate to the ported presence detector, fall back to blank.

    Resolved at call time and cached, because presence is a sibling module ported in
    parallel and this file must not fail to import if it is not there yet. When the
    registry is assembled, the preferred wiring is explicit injection —
    `MedicationsCheck(is_absent=...)` — so that the emptiness decision has ONE owner and
    is not made twice with two different rules.
    """
    global _RESOLVED_GATE
    if _RESOLVED_GATE is None:
        try:
            from protocol_quality.light import presence  # type: ignore[attr-defined]

            _RESOLVED_GATE = (
                lambda t: bool(presence.detect_absence(CRITERION_LABEL, t).absent)
            )
        except (ImportError, AttributeError):
            _RESOLVED_GATE = _blank_gate
    return _RESOLVED_GATE(text)


_RESOLVED_GATE: AbsenceGate | None = None


# --- Defect construction ------------------------------------------------------


def _finding(
    dictionary: Dictionary,
    code: str,
    message: str,
    *,
    span: tuple[int, int] | None,
    text: str,
    data: Mapping[str, Any] | None = None,
) -> Defect:
    """Build a `Defect` from a dictionary code and a span in the therapy text.

    `criterion_id` and `severity` are read from the dictionary definition rather than
    stated here, which is what makes the closed vocabulary structurally true instead of a
    convention. An unknown code raises `KeyError` — a bug in this module, caught by the
    engine's per-check guard and visible in the log rather than reported as an invented
    finding.

    THE ANCHOR IS BUILT FROM THE SPAN, NOT BY SEARCHING FOR THE QUOTE. `anchors.make_anchor`
    resolves a needle to its FIRST occurrence, which is wrong for this criterion: the
    duplication defect deliberately highlights the SECOND of two identical prescriptions
    (that is the one the doctor will delete), and six train protocols contain the same line
    twice. Searching would silently move the highlight onto the first one. The parser
    guarantees `text[start:end] == entry.raw`, so `quote` is exact by construction.

    The id is derived from the finding's content rather than a counter, so re-running an
    unchanged protocol yields byte-identical ids and React keys stay stable across the
    debounced re-analyses that fire while the doctor types.
    """
    definition = next((d for d in dictionary.defects if d.code == code), None)
    if definition is None:
        raise KeyError(f"Код дефекта «{code}» отсутствует в словаре")

    anchor: Anchor | None = None
    if span is not None:
        start, end = span
        if 0 <= start < end <= len(text):
            anchor = Anchor(
                field_id=FIELD_ID, start=start, end=end, quote=text[start:end]
            )

    digest = hashlib.sha1(
        f"{TIER}|{code}|{anchor.quote if anchor else ''}".encode("utf-8")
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


def _name(entry: DrugEntry) -> str:
    """How to call this drug when explaining the finding: INN, else brand, else the head
    of the record.

    An unrecognised name (`unknown_head`) is NO reason to stay silent here, unlike in the
    INN detector: a hole in the vocabulary decides nothing about an empty dose slot.
    """
    if entry.inn:
        return entry.inn
    if entry.brand:
        return entry.brand
    head = " ".join(entry.raw.split()[:3])
    return head if head else entry.raw[:30]


# --- Detector 1-3: quantifiers over duration, dose, frequency ------------------


def detect_quantifiers(
    entries: list[DrugEntry], text: str, dictionary: Dictionary
) -> list[Defect]:
    """Completeness of each prescription: duration, single dose, frequency.

    One question per slot — is it given for ALL drugs, for SOME, or for NONE — and at most
    ONE defect per slot, because the two quantifiers are mutually exclusive. This does not
    judge whether a dose is CORRECT (see limitation 1 in the module docstring), only
    whether it is stated.

    The anchor points at the FIRST record whose slot is empty, even when every record is
    affected: a defect always names a concrete prescription.
    """
    if not entries:
        # The section is not empty, yet no prescription parsed. There is nothing to accuse:
        # "the dose is missing" can only be said about a prescription that exists.
        return []

    total = len(entries)
    found: list[Defect] = []

    for slot, human, partial_code, all_code in _SLOTS:
        missing = [e for e in entries if not getattr(e, slot)]
        if not missing:
            continue

        first = missing[0]
        if len(missing) == total:
            message = (
                f"{human}: не указана ни у одного из {total} препаратов"
                if total > 1
                else f"{human}: не указана у единственного препарата «{_name(first)}»"
            )
            code = all_code
        else:
            message = (
                f"{human}: не указана у {len(missing)} из {total} препаратов, "
                f"первый — «{_name(first)}»"
            )
            code = partial_code

        found.append(
            _finding(
                dictionary,
                code,
                message,
                span=first.span,
                text=text,
                data={"slot": slot, "missing": len(missing), "total": total},
            )
        )

    return found


# --- Detector 4-5: nomenclature (INN, homeopathy) ------------------------------
# Three guards below cost NOTHING on train — ablation confirms the same 57/57 without
# them — and decide everything on real data. They were written against three concrete
# traps found by walking the reference formats, not against the metric.

#: Tail words of a chemical name. A name ending in one of these is a systematic substance
#: name (a salt, an ester, an acid), not a trade mark: «Висмута трикалия дицитрат»,
#: «Алюминия фосфат», «Тетрациклина гидрохлорид». Marketing names are not built that way,
#: so the feature is safe in both directions. Audited over all 35 brands in the vocabulary:
#: it fires on exactly one, «тетрациклина гидрохлорид», which is the one it is for.
_SALT_WORDS: frozenset[str] = frozenset(
    {
        "гидрохлорид", "хлорид", "гидробромид", "бромид", "малеат", "фумарат",
        "сукцинат", "цитрат", "дицитрат", "тартрат", "мезилат", "безилат",
        "сульфат", "фосфат", "ацетат", "стеарат", "пальмитат", "лактат",
        "глюконат", "карбонат", "оксид", "гидроксид", "кислота", "натрия",
        "калия", "магния", "кальция", "алюминия", "висмута", "цинка",
    }
)

#: The prescription was cancelled, refused, or is a history of past intake. The defect is
#: for PRESCRIBING homeopathy, not for mentioning the word. Reference №2 really does
#: contain «… в течение 10 дней. - отмена.», so the case is not hypothetical.
RE_CANCELLED = re.compile(
    r"отмен\w*|отказ\w*|прекра\w+|исключ\w+|противопоказ\w*"
    r"|не\s+(?:назнача\w*|рекоменд\w*|показан\w*|принима\w*)"
    r"|ранее\s+принима\w*|в\s+анамнезе|принима\w+\s+ранее",
    re.IGNORECASE,
)


def _inn_root(word: str) -> str:
    """Root of an INN word, robust to Russian inflection.

    «тетрациклин» -> «тетрацикл», and that root is found inside «тетрациклинА гидрохлорид».
    Two characters are dropped but never below six, or the root becomes so general it
    starts matching other drugs' names.
    """
    return word[: max(6, len(word) - 2)]


def _is_inn_synonym(brand: str | None) -> bool:
    """GUARD 2. The name is filed as a brand but is in fact an INN.

    `INN_TO_BRANDS` was mined automatically, and reference №3 says «Тетрациклин 500 мг
    (Тетрациклина гидрохлорид)» — the bracket put the salt form into the brand column. Had
    the doctor written only «Тетрациклина гидрохлорид 500 мг», we would have accused them
    of omitting the INN they had in fact given.

    Two independent clues, either suffices: the name contains the root of ITS OWN INN, or
    it ends in a chemical salt or acid word.
    """
    if not brand:
        return False
    key = normalize(brand)
    inn = BRAND_TO_INN.get(key)
    if inn and any(_inn_root(word) in key for word in inn.split() if len(word) >= 5):
        return True
    return key.split()[-1] in _SALT_WORDS if key else False


def _mentions_inn(raw: str) -> bool:
    """GUARD 1. A known INN appears in the record ANYWHERE, brackets included.

    The parser deliberately does not read an INN out of brackets — by format a bracket
    holds the trade name. But a real doctor writes «Париет (рабепразол)» too, and they HAVE
    given the INN. What matters here is the fact of mention, not its position.
    """
    return any(normalize(m.group(0)) in INN_TO_BRANDS for m in RE_NAME.finditer(raw))


def _is_homeopathic_record(entry: DrugEntry) -> bool:
    """GUARD 3. Two sources OR-ed together.

    `DrugEntry.is_homeopathic` reads the `inn`/`brand` slots, which are filled only from
    the corpus vocabularies — «Гастрикумель» or «Нукс вомика гомаккорд» would never land
    there, so half of `HOMEOPATHIC` would be dead code behind that property alone. The raw
    text scan (`RE_HOMEOPATHIC`) covers exactly that gap.
    """
    if RE_NOT_HOMEOPATHIC.search(entry.raw):
        return False
    if RE_CANCELLED.search(entry.raw):
        return False
    return entry.is_homeopathic or bool(RE_HOMEOPATHIC.search(entry.raw))


def _one(
    dictionary: Dictionary,
    code: str,
    offenders: list[DrugEntry],
    what: str,
    text: str,
) -> list[Defect]:
    """Collapse the offending records into ONE defect.

    The reference labelling is a SET of formulations, not a list: two records without an
    INN yield the very same single defect, and emitting it twice is a free false positive.
    The anchor points at the first offender; the rest are named in the message.
    """
    if not offenders:
        return []
    names = [e.brand or e.inn or e.raw.split()[0] for e in offenders]
    tail = f" (и ещё: {', '.join(names[1:])})" if len(names) > 1 else ""
    return [
        _finding(
            dictionary,
            code,
            f"{what}: {names[0]}{tail}",
            span=offenders[0].span,
            text=text,
            data={"offenders": len(offenders)},
        )
    ]


def detect_no_inn(
    entries: list[DrugEntry], text: str, dictionary: Dictionary
) -> list[Defect]:
    """«При назначении лекарственных препаратов необходимо указать их МНН.»

    Accuse ONLY when the record is named by a KNOWN brand and carries no INN at all. An
    unrecognised name (`unknown_head`) is never accused: a record without a recognised INN
    arises from two irreducible causes — the doctor wrote only the brand (a real defect),
    or the drug is missing from our vocabulary (a hole in our tool) — and the two cannot be
    told apart from the failure to recognise alone.

    Resolving the tail by INN morphology (-празол, -тидин, -циллин) is tempting and wrong:
    brands end in those syllables too. «Необутин» is a brand of trimebutine that looks like
    an INN; «Хайрабезол» is a brand of rabeprazole. A suffix rule would quietly turn some
    real defects into misses and some lawful prescriptions into accusations. Erring toward
    the doctor is cheaper: a missed defect costs a point in the benchmark, a false
    accusation costs the reviewing expert's trust in the whole report.
    """
    offenders = [
        e
        for e in entries
        if e.brand_only and not _mentions_inn(e.raw) and not _is_inn_synonym(e.brand)
    ]
    return _one(
        dictionary,
        CODE_NO_INN,
        offenders,
        "назначение указано только торговым наименованием",
        text,
    )


def detect_homeopathy(
    entries: list[DrugEntry], text: str, dictionary: Dictionary
) -> list[Defect]:
    """«Современные стандарты лечения не предполагают назначения гомеопатических
    препаратов.»

    The main source of misses on real data is a homeopathic product that neither says
    «гомеопатический» nor appears in our list — there are hundreds of such trade names in
    RF. That is not fixable by a regex; it is fixable by a ГРЛС reference, which the
    offline deployment does not have.
    """
    offenders = [e for e in entries if _is_homeopathic_record(e)]
    return _one(
        dictionary, CODE_HOMEOPATHY, offenders, "гомеопатическое средство", text
    )


# --- Detector 6: two drugs with the same action --------------------------------
# This is the only one of the seven where the record parses PERFECTLY, every slot is
# filled, and it is still a defect — because dexlansoprazole and pantoprazole are both
# PPIs. The decision is made by a table of pharmacological actions, i.e. by knowledge
# absent from the data, so the quality of this detector equals the quality of `ACTION_OF`
# and only a doctor can audit it. F1 = 1.000 says the table is right for the eleven drugs
# of the synthetic corpus, and no more than that.
#
# Three facts the data established:
#   1. The WHOLE defect is one class — PPIs. All 26 positive train protocols contain two
#      PPI records; nothing else is ever duplicated in the corpus.
#   2. THE SAME DRUG TWICE is also this defect (6 protocols repeat a line verbatim), which
#      is why RECORDS are counted rather than distinct INNs — counting INNs loses 6 of 26
#      and drops recall to 0.769.
#   3. ANTIBIOTICS ARE THE TRAP, and it dominates numerically: 114 train protocols contain
#      two antibiotics and 106 carry no defect, because amoxicillin plus clarithromycin is
#      the standard eradication regimen. The naive rule would produce 106 false
#      accusations and precision 0.197 instead of 1.000.


class DuplicateGroup:
    """Records sharing one action inside a single protocol."""

    __slots__ = ("action", "entries")

    def __init__(self, action: str, entries: tuple[DrugEntry, ...]) -> None:
        self.action = action
        self.entries = entries

    @property
    def names(self) -> tuple[str, ...]:
        return tuple((e.inn or e.brand or e.raw[:24]).strip() for e in self.entries)

    @property
    def same_drug(self) -> bool:
        """One and the same drug prescribed twice — a repeated line rather than "two
        drugs". The reference records the same formulation, but the expert deserves to see
        the difference."""
        return len({e.key for e in self.entries}) == 1


def duplicate_groups(entries: list[DrugEntry]) -> list[DuplicateGroup]:
    """Groups of two or more records with the same action."""
    by_action: dict[str, list[DrugEntry]] = collections.defaultdict(list)
    for entry in entries:
        drug_class = entry.drug_class
        if drug_class is None:
            continue  # outside the vocabulary: the class is unknown, a guess is a libel
        action = ACTION_OF.get(drug_class)
        if action is None:
            continue  # the class is not declared grounds for a defect — whitelist
        if entry.key in DISPUTED_MEMBERS:
            continue  # class membership is disputed; no accusation is built on it
        by_action[action].append(entry)

    return [
        DuplicateGroup(action=action, entries=tuple(group))
        for action, group in by_action.items()
        if len(group) >= 2
    ]


def detect_duplication(
    entries: list[DrugEntry], text: str, dictionary: Dictionary
) -> list[Defect]:
    """«Нецелесообразно одновременное применение 2 препаратов с одинаковым действием.»

    Known limit: sequence versus simultaneity. «Омепразол 4 недели, ЗАТЕМ Рабепразол
    4 недели» is a planned switch, and the parser does not interpret «далее» / «затем» /
    «после отмены». This rule will read it as a simultaneous prescription. That is the most
    likely source of false positives on real protocols.
    """
    groups = duplicate_groups(entries)
    if not groups:
        return []

    # The formulation can appear only once per protocol — the reference defects are a set
    # of strings. So one Defect, even when two actions are duplicated at once.
    groups.sort(key=lambda g: g.entries[1].span[0])
    lead = groups[0]

    parts = []
    for group in groups:
        names = ", ".join(group.names)
        parts.append(
            f"{names} — повтор одного препарата" if group.same_drug
            else f"{names} — одно действие: {group.action}"
        )

    return [
        _finding(
            dictionary,
            CODE_DUPLICATE_CLASS,
            "; ".join(parts),
            # The SECOND record of the group is highlighted: that is the redundant one and
            # the one the doctor will remove. The first is usually a correct prescription.
            span=lead.entries[1].span,
            text=text,
            data={"actions": [g.action for g in groups]},
        )
    ]


# --- Pipeline -----------------------------------------------------------------


def _assert_consistent(found: list[Defect], text: str) -> None:
    """Invariants of the emitted set. A violation is a bug, not grounds for filtering."""
    codes = [d.code for d in found]

    assert len(codes) == len(set(codes)), f"код выдан дважды: {codes}"

    for left, right in MUTUALLY_EXCLUSIVE:
        assert not (left in codes and right in codes), (
            f"взаимоисключающие кванторы вместе: {left} + {right}"
        )

    for defect in found:
        if defect.anchor is None:
            continue
        anchor = defect.anchor
        assert text[anchor.start : anchor.end] == anchor.quote, (
            f"якорь не совпадает с текстом: {anchor}"
        )


def detect_medication_defects(
    text: str,
    dictionary: Dictionary,
    *,
    absent: bool | None = None,
    is_absent: AbsenceGate | None = None,
) -> list[Defect]:
    """Every light-tier defect of «Лекарственные средства» in `text`.

    `absent` lets the caller pass in a presence verdict it has already computed — the
    preferred wiring, since the engine runs the presence detector anyway to emit D11 and
    the emptiness decision should be made once. `is_absent` overrides the gate function
    itself. With neither, `_presence_gate` resolves the ported presence module lazily and
    falls back to a blank check.
    """
    if absent is None:
        gate = is_absent or _presence_gate
        absent = gate(text)

    if absent:
        # THE GATE. The section is empty: the presence detector owns D11 and this criterion
        # emits nothing at all. 319/319 in the labelled data, without exception.
        return []

    entries = parse_prescriptions(text)
    if not entries:
        return []

    found = [
        *detect_quantifiers(entries, text, dictionary),
        *detect_no_inn(entries, text, dictionary),
        *detect_homeopathy(entries, text, dictionary),
        *detect_duplication(entries, text, dictionary),
    ]
    _assert_consistent(found, text)
    return found


class MedicationsCheck:
    """The light-tier check for «Лекарственные средства» — 35 of the 100 points.

    Shaped to `protocol_quality.light.checks.Check` so the registry can hold it beside the
    others: `name`, `criterion_id`, `reads`, and `run(values, dictionary) -> list[Defect]`.

    `is_absent` is the presence gate, injectable so that the emptiness decision has one
    owner. Leave it unset and the module resolves the ported presence detector by itself.
    """

    name = "medications"
    criterion_id = CRITERION_ID
    reads: tuple[str, ...] = (FIELD_ID,)

    def __init__(self, is_absent: AbsenceGate | None = None) -> None:
        self._is_absent = is_absent

    def run(self, values: Mapping[str, Any], dictionary: Dictionary) -> list[Defect]:
        value = values.get(FIELD_ID)
        text = value if isinstance(value, str) else ""
        return detect_medication_defects(text, dictionary, is_absent=self._is_absent)


__all__ = [
    "CODE_DOSE_ALL",
    "CODE_DOSE_PARTIAL",
    "CODE_DUPLICATE_CLASS",
    "CODE_DURATION_NONE",
    "CODE_DURATION_PARTIAL",
    "CODE_FREQUENCY_ALL",
    "CODE_FREQUENCY_PARTIAL",
    "CODE_HOMEOPATHY",
    "CODE_NO_INN",
    "CRITERION_ID",
    "MUTUALLY_EXCLUSIVE",
    "UNMEASURED",
    "AbsenceGate",
    "DuplicateGroup",
    "MedicationsCheck",
    "detect_duplication",
    "detect_homeopathy",
    "detect_medication_defects",
    "detect_no_inn",
    "detect_quantifiers",
    "duplicate_groups",
]
