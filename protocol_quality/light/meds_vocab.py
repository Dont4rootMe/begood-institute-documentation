"""Prescription parsing for «Лекарственные средства» — the vocabulary and slot layer.

Ported verbatim in behaviour from `research/meds.py`. This module does NOT decide
anything: it cuts the therapy field into individual prescriptions and fills each one's
slots (INN / brand / form / dose / frequency / timing / duration). "Dose is missing" is a
verdict, and verdicts live in `medications.py`. Here an empty slot is just `None`.

Split rationale: everything below is either a NAME TABLE or a PARSE RULE, and both are
domain data that a doctor may want to review or extend. The seven detectors that sit on
top of it are policy, and policy changes for different reasons than vocabulary does.

WHAT THE 100% NUMBERS ON TRAIN ACTUALLY MEAN — read before trusting them
    The synthetic half of the corpus (521 filled fields) consists of THIRTY-SIX unique
    prescription strings: eleven templates plus twenty-five truncations of them, and the
    truncations are how the defects were manufactured. Full coverage there measures that
    thirty-six strings parse into thirty-six strings. The only real-world formats in the
    project are the 8 filled reference fields, where 10.6% of the text does not parse.

    Practical consequence: the tables below were MINED FROM THE CORPUS and are therefore
    incomplete by construction. An unknown drug comes back as `inn=None, brand=None`
    (`unknown_head`), and detectors must SKIP such records rather than accuse the doctor.
    A hole in our dictionary is not a defect in the protocol.

THE ONE NUMBER WITH AN EXTERNAL ARBITER
    Slots were reconciled against the reference labelling on 364 filled train protocols
    with zero disagreements on any of six features:
        duration: 0 records -> 16 protocols, exactly those labelled «ни для одного»
                  some      -> 33, exactly «не для всех»;  all -> 315, exactly no defect
        dose:     some -> 20, exactly «для части»
        frequency:some -> 21, exactly «для части»
        homeopathy / brand-without-INN / same-class duplicate: 0 disagreements
    That does not make the parser good — the synthetic data is degenerate. It makes the
    quantifier semantics («all» / «some» / «none») a READ FACT rather than a guess.

KNOWN PARSER HOLES, measured on the 8 real reference fields
    1. STEPPED REGIMENS. «20 мг 2 раза в день 15 дней, ДАЛЕЕ 1 раз в день 15 дней» is one
       record with two phases; only the first is returned. Largest known hole.
    2. CANCELLATION. «Гиосцина бутилбромид (Бускопан) … 10 дней. - отмена.» is returned as
       an active prescription. Clinically the opposite meaning.
    3. A COMMENT OR AN UNKNOWN DRUG ON ITS OWN LINE glues onto the previous record,
       because line splitting looks for a KNOWN drug name to start a new one.
    4. TYPOS INSIDE A WORD kill the whole atom («завтарка», «наночь», a hyphenated break).
       The regexes are not fuzzy and must not become fuzzy here.
    5. BOTTLE VOLUME IS NOT A DOSE. «капли … во флаконе 100 мл, по 20 капель 3 раза в
       день» yields dose='100 мл'. Concentration always beats count.
    6. DOSAGE FORM is recognised for only 39% of real records, and that is honest: in
       «100 мг по 1 таб» the «таб» is a single intake, not the declared form.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

#: Label of the criterion this module serves, spelled as the reference справочник spells
#: it. Used by the presence gate in `medications.py`.
CRITERION_LABEL = "Лекарственные средства"

#: Form-schema field id holding the therapy text. Anchors address this field.
FIELD_ID = "medications"


# --- Vocabularies mined from the corpus ---------------------------------------
# Harvested by walking all 609 dataset rows: every «МНН (Бренд)» construction parsed,
# brands split on «, » and « или ». Keys are normalised (see `normalize`).

#: INN -> brands seen in the corpus.
INN_TO_BRANDS: dict[str, frozenset[str]] = {
    # -- synthetic half (train/test): eleven templates ---------------------------
    "амоксициллин": frozenset({"флемоксин"}),
    "висмута трикалия дицитрат": frozenset({"де-нол", "улькавис"}),
    "гомеопатический комплекс": frozenset({"гастритол"}),
    "декслансопразол": frozenset({"дексилант"}),
    "итоприд": frozenset({"ганатон", "итомед", "ретч"}),
    "кларитромицин": frozenset({"клацид"}),
    "омепразол": frozenset({"омез"}),
    "пантопразол": frozenset({"нольпаза"}),
    "рабепразол": frozenset({"париет", "разо", "хайрабезол", "хайробезол"}),
    "ребамипид": frozenset({"ребагит", "гастростат"}),
    "эзомепразол": frozenset({"нексиум"}),
    # -- reference only (real protocols) ----------------------------------------
    "гиосцина бутилбромид": frozenset({"бускопан"}),
    "метронидазол": frozenset({"трихопол", "клион", "метрогил"}),
    "симетикон": frozenset({"эспумизан", "эспумизан экстра"}),
    "тетрациклин": frozenset({"тетрациклина гидрохлорид"}),
    "тримебутин": frozenset({"тримедат", "тримедат форте", "необутин", "необутин ретард"}),
    "тримебутина малеат": frozenset({"тримедат форте", "необутин ретард"}),
    "урсодезоксихолевая кислота": frozenset({"урсосан", "урсофальк", "урдокса"}),
    "saccharomyces boulardii": frozenset({"энтерол"}),
    # Appear in reference WITHOUT an INN in brackets — the INN was filled in from the
    # product leaflet so that `BRAND_TO_INN` can expand them.
    "альгинат натрия": frozenset({"гевискон"}),  # Гевискон = alginate + antacids
    "stw 5": frozenset({"иберогаст"}),  # herbal complex; the INN as such IS «STW 5»
}

#: Brand -> INN. This is what lets us recognise «Париет» in a record that names no INN,
#: i.e. tell a real «no INN given» defect apart from a hole in our own vocabulary.
BRAND_TO_INN: dict[str, str] = {
    brand: inn for inn, brands in INN_TO_BRANDS.items() for brand in brands
}

# The four tuples below are not read by the parser (it works by regex) — they are for the
# reviewer, and they record what the corpus ACTUALLY contained. They are the evidence
# behind the regexes, and they show how narrow the corpus vocabulary is.

#: Dosage forms actually seen: таблетки 1345, капсулы 247, капли 47, «таб.» 5, «капс.» 2.
FORMS_OBSERVED: tuple[str, ...] = ("таблетки", "капсулы", "капли", "таб.", "капс.")

#: Doses actually seen: 20/30/40/50/100/120/250/300/500/1000 мг, «по 20 капель»,
#: «по 1 саше», «10 мл». The only non-metric dose in the corpus is homeopathic drops.
DOSE_UNITS_OBSERVED: tuple[str, ...] = ("мг", "мл", "капель", "саше")

#: Durations actually seen: 4 недели (814), 14 дней (321), 8 недель (179), 3 недели (169),
#: 1 месяц (49), plus a handful of «15 дней», «2 мес», «в течение 7 дней».
DURATION_UNITS_OBSERVED: tuple[str, ...] = ("дней", "недели", "недель", "месяц", "мес")

#: Frequencies actually seen: «3 раза в день» (579), «2 раза в день» (461), «1 раз в день»
#: (407), «4 раза в день» (169), plus «…в сутки» and the messy reference forms
#: «3рв день», «х 2 раза день», «утром и вечером».
FREQUENCY_OBSERVED: tuple[str, ...] = (
    "1 раз в день", "2 раза в день", "3 раза в день", "4 раза в день",
)


# --- Domain knowledge: not in the data, a doctor must review it ---------------
# Each line carries its justification, because the class decides whether «Нецелесообразно
# одновременное применение 2 препаратов с одинаковым действием» fires. A mistake here is
# a false accusation costing 18 of the criterion's 35 points, so disputed cases are
# called out explicitly rather than buried.

DRUG_CLASS: dict[str, str] = {
    # -- Proton pump inhibitors (ИПП) -------------------------------------------
    # One mechanism: irreversible blockade of the parietal cell H+/K+-ATPase. Two PPIs at
    # once have no demonstrated benefit — this is what «одинаковое действие» means.
    "омепразол": "ИПП",           # class prototype, benzimidazole
    "пантопразол": "ИПП",         # benzimidazole, fewest drug interactions
    "рабепразол": "ИПП",          # benzimidazole, least CYP2C19-dependent
    "эзомепразол": "ИПП",         # S-isomer of omeprazole — same mechanism, not a new PPI
    "декслансопразол": "ИПП",     # R-isomer of lansoprazole, dual release
    "лансопразол": "ИПП",         # not seen in the corpus, added for class completeness
    # -- Prokinetics -------------------------------------------------------------
    # Speed gastric emptying via D2 blockade; not co-prescribed.
    "итоприд": "прокинетик",      # D2 antagonist + acetylcholinesterase inhibitor
    "домперидон": "прокинетик",   # D2 antagonist, not seen in the corpus
    "метоклопрамид": "прокинетик",  # D2 antagonist, not seen in the corpus
    "тримебутин": "прокинетик",   # DISPUTED: peripheral opioid receptor agonist, a
    "тримебутина малеат": "прокинетик",  # motility regulator rather than a classic
                                  # prokinetic. Whether it duplicates itopride is a
                                  # doctor's call; see DISPUTED_MEMBERS, which stops any
                                  # accusation from being built on it.
    # -- Mucosal protectants -----------------------------------------------------
    # Reinforce the mucosal barrier by DIFFERENT mechanisms, so rebamipide plus bismuth is
    # a clinically sensible combination — see the ACTION_OF whitelist below.
    "ребамипид": "гастропротектор",   # induces prostaglandins, restores the barrier
    "висмута трикалия дицитрат": "гастропротектор",  # film-forming + anti-H. pylori
    "сукральфат": "гастропротектор",  # not seen in the corpus
    # -- Antibiotics (H. pylori eradication) -------------------------------------
    # An eradication regimen deliberately contains TWO antibiotics (amoxicillin plus
    # clarithromycin). That is the standard of care, not a defect, and the duplication
    # detector must exclude this class or it condemns every correct regimen.
    "амоксициллин": "антибиотик",     # penicillin, cell wall synthesis inhibitor
    "кларитромицин": "антибиотик",    # macrolide, protein synthesis inhibitor
    "метронидазол": "антибиотик",     # nitroimidazole, clarithromycin alternative
    "тетрациклин": "антибиотик",      # quadruple therapy under resistance
    "левофлоксацин": "антибиотик",    # fluoroquinolone, second-line regimen
    # -- H2 blockers -------------------------------------------------------------
    # Suppress secretion via H2 receptors. Sharing a GOAL with PPIs but not a mechanism,
    # so they are a SEPARATE class here — see the note in ACTION_OF.
    "фамотидин": "H2-блокатор",   # not seen in the corpus
    "ранитидин": "H2-блокатор",   # withdrawn in RF, kept for recognition
    # -- Antacids / alginates ----------------------------------------------------
    # Symptomatic, taken on demand; a course duration is often legitimately absent.
    "альгинат натрия": "антацид",     # Gaviscon: an alginate raft over the contents
    "алюминия фосфат": "антацид",     # Phosphalugel, not seen in the corpus
    "симетикон": "ветрогонное",       # defoamer, does not touch acidity
    # -- Antispasmodics ----------------------------------------------------------
    "гиосцина бутилбромид": "спазмолитик",   # muscarinic blocker (Buscopan)
    "дротаверин": "спазмолитик",             # myotropic, not seen in the corpus
    "мебеверин": "спазмолитик",              # myotropic, not seen in the corpus
    # -- Enzymes -----------------------------------------------------------------
    "панкреатин": "фермент",      # not seen in the corpus, added for completeness
    # -- Everything else seen in reference ---------------------------------------
    "урсодезоксихолевая кислота": "желчная кислота",  # for biliary reflux
    "saccharomyces boulardii": "пробиотик",           # cover for antibiotic therapy
    "гомеопатический комплекс": "гомеопатия",         # see HOMEOPATHIC
    "stw 5": "фитопрепарат",      # Iberogast is a HERBAL extract, NOT homeopathy. The two
                                  # must not be conflated: the homeopathy defect would be
                                  # an unlawful accusation against it.
}

#: Classes in which prescribing two drugs at once is NORMAL rather than a defect. Without
#: this exemption the duplication detector condemns the standard eradication regimen.
#: Kept for documentation and for anyone auditing `DRUG_CLASS`; the live rule is the
#: ACTION_OF whitelist, which is strictly safer — see its docstring.
CLASS_DUPLICATES_ALLOWED: frozenset[str] = frozenset({"антибиотик"})

#: Homeopathy. The synthetic corpus contains exactly one such product, Гастритол, whose
#: INN is literally «Гомеопатический комплекс». The list is extended with known
#: gastroenterological homeopathic products because in real protocols the word
#: «гомеопатический» may not appear at all.
HOMEOPATHIC: frozenset[str] = frozenset(
    {
        "гомеопатический комплекс",  # from the corpus: «Гомеопатический комплекс (Гастритол)»
        "гастритол",                 # from the corpus: brand, drops, 46 records
        # Below: domain knowledge, NOT present in the shipped corpus.
        "нукс вомика",               # Nux vomica, classic homeopathic remedy
        "нукс вомика гомаккорд",     # Heel combination product
        "гастрикумель",              # Heel combination product
        "дуоденохеель",              # Heel combination product
        "мукоза композитум",         # Heel combination product
        "эдас",                      # Russian homeopathic drops line
        "берберис гомаккорд",        # Heel combination product
    }
)

#: Further domain knowledge for the raw-text scan. NONE of these occurs in the shipped
#: corpus — it is groundwork for real protocols, where the prescription will not say
#: «гомеопатический». Chosen among gastroenterological products actually prescribed in RF.
HOMEOPATHIC_EXTRA: frozenset[str] = frozenset(
    {
        "хепель",               # Heel, combination, hepatobiliary and GI
        "спаскупрель",          # Heel, combination antispasmodic
        "момордика композитум",  # Heel, injectable, pancreas
        "гепар композитум",     # Heel, injectable, hepatobiliary
        "эрбисол",              # marketed as a complex, homeopathic dilutions
        "нукс вомика-гомаккорд",  # hyphenated spelling variant
        "гастрикумель тбл",     # appears glued to the form in MIS exports
        "ренель",               # Heel
        "хелидониум-гомаккорд",  # Heel, biliary
    }
)

#: NOT homeopathy, however similar it looks. Herbal preparations and probiotics have a
#: thin evidence base, but the reference formulation accuses of HOMEOPATHY specifically.
#: This set is what keeps the accusation from spreading to them.
NOT_HOMEOPATHIC: frozenset[str] = frozenset(
    {
        "stw 5",              # Iberogast — an alcoholic extract of nine herbs
        "иберогаст",
        "saccharomyces boulardii",  # probiotic, a live yeast strain
        "энтерол",
    }
)

#: Pharmacological class -> the ACTION that makes two of them redundant together.
#:
#: A WHITELIST BY CONSTRUCTION: a class absent from here can never produce an accusation.
#: The reference formulation says «с одинаковым ДЕЙСТВИЕМ», not «одного класса», so the
#: key is the action and the class merely maps into it — which allows two classes to share
#: an action, or to stay separate.
#:
#: Why a whitelist and not «any class except antibiotics» (the shape `meds.py` used):
#: on train both give identical results, because the corpus never repeats a class that is
#: neither a PPI nor an antibiotic. They diverge on data the corpus lacks, and there the
#: blacklist is wrong — «Ребамипид + Висмута трикалия дицитрат» are both
#: «гастропротектор» in `DRUG_CLASS` yet are deliberately combined. Adding a drug to
#: `DRUG_CLASS` must not silently widen who gets accused.
ACTION_OF: dict[str, str] = {
    # -- confirmed by data: 26 of 26 positive train examples ---------------------
    "ИПП": "подавление секреции (ИПП)",
    # Irreversible H+/K+-ATPase blockade. A second PPI adds no suppression, only
    # interactions and cost.
    #
    # -- domain knowledge, ZERO support in the data (never duplicated in the corpus) --
    "прокинетик": "стимуляция моторики",
    # Itopride, domperidone, metoclopramide are all D2 antagonists. Two of them double the
    # extrapyramidal risk for no gain. See DISPUTED_MEMBERS.
    "H2-блокатор": "подавление секреции (H2)",
    # EASILY REVISED DECISION: H2 blockers get their OWN action, distinct from PPIs, so
    # «омепразол + фамотидин» is NOT a defect here. Formally they share the goal of
    # reducing acidity. But adding a bedtime H2 blocker to a PPI is a recognised tactic
    # for nocturnal acid breakthrough — a deliberate choice, not a duplicate. There is no
    # data either way (the corpus contains no H2 blockers at all) and the cost of being
    # wrong is an 18-point false accusation. To start treating that pair as a defect,
    # write the ИПП action string here; nothing else needs to change.
}

#: Drugs whose class assignment is disputed enough that no accusation may rest on it.
#: A pair containing one of these is skipped silently. Trimebutine is flagged as disputed
#: in `DRUG_CLASS` too: it is a peripheral opioid receptor agonist and a motility
#: regulator (it can both speed up and slow down), not a classic D2 antagonist.
DISPUTED_MEMBERS: frozenset[str] = frozenset({"тримебутин", "тримебутина малеат"})

#: Classes EXPLICITLY left without an action. The comments matter more than the mapping:
#: they record that the silence was decided, not forgotten. Nothing reads this at runtime;
#: it is audited against `DRUG_CLASS` by the tests.
DELIBERATELY_NOT_DUPLICATION: dict[str, str] = {
    "антибиотик": "эрадикация H. pylori требует ДВУХ антибиотиков — 106 протоколов train "
                  "с амоксициллином и кларитромицином не помечены дефектом",
    "гастропротектор": "ребамипид и висмут защищают слизистую РАЗНЫМИ механизмами, "
                       "сочетание осмысленно; в корпусе пара не встречается",
    "антацид": "приём «по требованию», разные соли сочетают штатно",
    "спазмолитик": "нет данных; миотропный и М-холиноблокатор — разные механизмы",
    "фермент": "нет данных",
    "желчная кислота": "нет данных",
    "пробиотик": "нет данных; штаммы сочетают намеренно",
    "ветрогонное": "нет данных",
    "фитопрепарат": "нет данных",
    "гомеопатия": "у гомеопатии свой дефект — назначение как таковое, а не дублирование",
}


# --- Normalisation ------------------------------------------------------------

_DASHES = str.maketrans({"–": "-", "—": "-", " ": " "})


def normalize(text: str) -> str:
    """Dictionary lookup key: case, ё, dashes, whitespace, trailing punctuation."""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES)
    text = text.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", text).strip(" .,:;-")


# --- Slots --------------------------------------------------------------------
# Extraction is not a positional grammar but a set of independent regexes with CLAIMING:
# whichever slot matches first takes the character range and later ones cannot reach into
# it. Order runs from most specific to most general. That is sturdier than a grammar,
# because real protocols reorder the slots freely — both «утром за 30 мин до еды» and
# «за 30 мин до еды утром» occur in the corpus.

_NUM = r"\d+(?:[.,]\d+)?(?:\s*-\s*\d+(?:[.,]\d+)?)?"

#: Frequency. «3 раза в день», «1 раз в сутки», «1-2 раза в сутки», «3рв день» (reference),
#: «х 2 раза в день» (reference). Verified not to collide with «14 дней»: no «раз» there.
RE_FREQUENCY = re.compile(
    rf"(?:[хx]\s*)?"
    rf"(?:(?:по\s+)?{_NUM}\s*раз(?:а|ов)?\s*(?:в|/)?\s*(?:день|сутки|дн\.?|сут\.?|неделю)"
    rf"|{_NUM}\s*р\s*[вх]?\s*(?:в\s*)?(?:день|сутки)"
    rf"|{_NUM}\s*р/(?:д|с))",
    re.IGNORECASE,
)

#: Frequency in words. Occurs only in reference («по 1 таб утром и вечером»), but without
#: it the detector calls frequency missing where the doctor did state it — an 18-point
#: false accusation.
RE_WORD_FREQUENCY = re.compile(
    r"(?:утром\s+и\s+(?:вечером|на\s+ночь)|"
    r"(?:дважды|трижды|однократно)(?:\s+в\s+(?:день|сутки))?)",
    re.IGNORECASE,
)

#: Route of administration. Neither a timing nor a frequency — a slot this module does not
#: expose, but does claim, so that «внутрь» stops settling into `timing` (it did: «внутрь
#: по 1 таб 2 раза в день за 30 минут до еды» yielded timing='внутрь' and lost the real
#: condition).
RE_ROUTE = re.compile(
    r"\b(?:внутрь|перорально|сублингвально|ректально|в/м|в/в)\b", re.IGNORECASE
)

#: Dose as concentration: «20 мг», «1000 мг», «500мг», «10 мл», «по 250 мг».
RE_DOSE_STRENGTH = re.compile(
    rf"(?:по\s*)?{_NUM}\s*(?:мг|мкг|мл|г|ЕД|МЕ)\b\.?", re.IGNORECASE
)

#: Dose as a count, when no concentration is given: «по 20 капель», «по 1 саше», «по 1 таб».
#: Separate from concentration because in reference the two COEXIST («100 мг по 1 таб»),
#: and then the dose is the concentration while «по 1 таб» is a single intake: it is
#: claimed (otherwise it would count as lost text) but not exposed.
RE_DOSE_COUNT = re.compile(
    rf"(?:по\s*)?{_NUM}\s*(?:капель|капли|капл\.?|саше|таблетк\w*|таб\w*\.?|табл?\.?|"
    rf"капс\w*\.?|кап\.?|т\b|шт\w*\.?|пакетик\w*)",
    re.IGNORECASE,
)

#: Duration. Requires the digit IMMEDIATELY before the unit, so «3 раза в день» does not
#: become a duration: «раза в» stands between «3» and «день».
RE_DURATION = re.compile(
    rf"(?:в\s*течение\s*)?{_NUM}\s*"
    rf"(?:недел[а-я]*|нед\.?|дн[а-я]*|день|месяц[а-я]*|мес\.?|год[а-я]*|лет)\b",
    re.IGNORECASE,
)

#: Intake conditions. Atoms; adjacent atoms separated only by spaces or a comma are glued
#: into one slot — «утром натощак», «за 30 мин до еды утром».
_TIMING_ATOMS = (
    # The full form MUST come first: Python alternation is ordered, and the short variant
    # «за 30 мин» would otherwise eat the head of «за 30 мин до еды».
    rf"(?:за|через)\s*{_NUM}\s*(?:мин\w*|час\w*|ч)\.?\s*"
    rf"(?:до|после|перед)\s*(?:еды|едой|сна|приема\s+пищи|приёма\s+пищи|приемом\s+пищи|"
    rf"приёмом\s+пищи|завтрака|обеда|ужина|завтраком|пищи)",
    r"вне\s+зависимости\s+от\s+(?:приема|приёма)\s+пищи",
    r"(?:не\s*)?зависимо\s+от\s+(?:приема|приёма)\s+пищи",
    r"независимо\s+от\s+(?:приема|приёма)\s+пищи",
    r"(?:до|после|перед)\s+(?:еды|едой|приема\s+пищи|приёма\s+пищи|приемом\s+пищи|"
    r"приёмом\s+пищи)",
    r"во\s+время\s+еды",
    r"натощак",
    r"на\s*ночь",
    r"перед\s+сном",
    r"утром",
    r"вечером",
    r"днем",
    # The truncated form comes last: reference contains the inversion «до еды за 30 мин».
    rf"(?:за|через)\s*{_NUM}\s*(?:мин\w*|час\w*)",
)
RE_TIMING = re.compile("|".join(f"(?:{a})" for a in _TIMING_ATOMS), re.IGNORECASE)

#: Marks of a REAL intake condition — they pick, among several matched groups, the one
#: that answers "when relative to food" rather than "in the morning".
_TIMING_CORE = ("ед", "пищ", "натощак", "сна", "завтрак", "обед", "ужин")

RE_FORM = re.compile(
    r"\b(?:таблетк\w*|таблет\w*|табл\.?|таб\.?|капсул\w*|капс\.?|капл\w*|"
    r"суспензи\w*|сироп\w*|порош\w*|саше|раствор\w*|гел[ья]\w*|флакон\w*|"
    r"драже|гранул\w*)\b\.?",
    re.IGNORECASE,
)

#: A bracket counts as a brand only if it holds no prepositions or verbs. Otherwise it is
#: the doctor's aside: «(утром)», «(для снижения возможных побочных эффектов)».
RE_BRACKET = re.compile(r"\(([^)]*)\)")
_NOT_A_BRAND = re.compile(
    r"\b(?:для|при|если|чтобы|снижения|возможных|побочных|эффектов|или\s+по|"
    r"утром|вечером|натощак|до|после|во\s+время)\b",
    re.IGNORECASE,
)

#: Noise at the head of a record: numbering and list bullets. The dosage form («Таб.
#: Ребамипид …») is NOT stripped here — that is a content slot, not noise. A bare digit
#: («3 гевискон 10мл…») is numbering too, but may only be stripped when what follows is
#: NOT a unit of measure: otherwise the record «500мг …» would lose its dose.
RE_LEAD_NOISE = re.compile(
    r"^(?:\s*(?:\d+\s*[.)]|[-–—•*+])\s*)+"
    r"|^\s*\d{1,2}\s+(?!мг|мкг|мл|г\b|ЕД|МЕ|таб|табл|капс|кап|саше|шт|раз|недел|нед|"
    r"дн|день|мес|мин|час|ч\b)(?=[А-Яа-яЁёA-Za-z])",
    re.IGNORECASE,
)

#: Every known name — INNs and brands, longest first. Lookup is by dictionary, not by
#: position: real protocols reorder slots freely, and «Тетрациклин 500 мг (Тетрациклина
#: гидрохлорид)» puts the bracket AFTER the dose. Positional parsing lies on that.
_KNOWN_NAMES: tuple[str, ...] = tuple(
    sorted(set(INN_TO_BRANDS) | set(BRAND_TO_INN), key=len, reverse=True)
)
RE_NAME = re.compile(
    r"(?<![А-Яа-яЁёA-Za-z])(?:"
    + "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in _KNOWN_NAMES)
    + r")(?![А-Яа-яЁёA-Za-z])",
    re.IGNORECASE,
)

#: Homeopathy by NAME and by NOMENCLATURE CONVENTION, scanned over the raw record text.
#: The raw scan is required because `DrugEntry.is_homeopathic` reads the `inn`/`brand`
#: slots, and those are filled only from the corpus vocabularies — «Гастрикумель» would
#: never land there and would go to `unknown_head` instead.
#: «композитум» and «гомаккорд» are Heel trade conventions applied ONLY to homeopathic
#: lines; «-хеель»/«-хель» is the manufacturer inside the product name.
#: Dilution notation («D6», «C30») is DELIBERATELY excluded: «D3» is indistinguishable
#: from vitamin D3 and «С 500» from vitamin C (the Cyrillic С is a homoglyph of the Latin
#: one). It would buy a couple of points of recall at the price of accusing vitamins.
_HOMEOPATHIC_NAMES: tuple[str, ...] = tuple(
    sorted(HOMEOPATHIC | HOMEOPATHIC_EXTRA, key=len, reverse=True)
)
RE_HOMEOPATHIC = re.compile(
    r"(?<![А-Яа-яЁёA-Za-z])(?:"
    + "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in _HOMEOPATHIC_NAMES)
    + r"|гомеопат\w*"          # «гомеопатический комплекс», «гомеопатические гранулы»
    + r"|\w*гомаккорд"         # Heel convention: Нукс вомика гомаккорд, Берберис гомаккорд
    + r"|\w*композитум"        # Heel convention: Мукоза композитум, Момордика композитум
    + r"|\w*хе+ль"             # Дуоденохеель, Траумель — «-хеель»/«-хель»
    + r")",
    re.IGNORECASE,
)

#: Explicitly NOT homeopathy, however adjacent on the shelf. Holds the boundary of the
#: reference formulation, which accuses of HOMEOPATHY specifically.
RE_NOT_HOMEOPATHIC = re.compile(
    r"(?<![А-Яа-яЁёA-Za-z])(?:"
    + "|".join(
        re.escape(n).replace(r"\ ", r"\s+")
        for n in sorted(NOT_HOMEOPATHIC, key=len, reverse=True)
    )
    + r")(?![А-Яа-яЁёA-Za-z])",
    re.IGNORECASE,
)


def _is_header(line: str) -> bool:
    """A heading line inside the field: «ДОбавить:», «Через 2 недели:».

    Neither a prescription nor a continuation of the previous one — without this,
    «Гевискон … 10 дней.\\nДОбавить:» merged into one record and dragged a foreign tail
    into the highlight.
    """
    body = line.strip()
    return (
        body.endswith(":")
        and not RE_NAME.search(body)
        and not RE_DOSE_STRENGTH.search(body)
    )


@dataclass(frozen=True, slots=True)
class DrugEntry:
    """One prescription. An empty slot is `None`, and that is ALL this module claims:
    the "defect" verdict belongs to the detector, not to the parser."""

    raw: str
    inn: str | None
    brand: str | None
    form: str | None
    dose: str | None
    frequency: str | None
    timing: str | None
    duration: str | None
    span: tuple[int, int]

    # -- derived features the detectors need ------------------------------------

    @property
    def key(self) -> str | None:
        """Vocabulary key: the INN, or the INN expanded from the brand."""
        if self.inn:
            return normalize(self.inn)
        if self.brand:
            return BRAND_TO_INN.get(normalize(self.brand))
        return None

    @property
    def drug_class(self) -> str | None:
        key = self.key
        return DRUG_CLASS.get(key) if key else None

    @property
    def is_homeopathic(self) -> bool:
        names = {normalize(n) for n in (self.inn, self.brand) if n}
        if names & NOT_HOMEOPATHIC:
            return False
        return bool(names & HOMEOPATHIC) or any("гомеопат" in n for n in names)

    @property
    def brand_only(self) -> bool:
        """Named by a brand with no INN given — a candidate for the «указать МНН» defect.

        `brand_only` rather than `inn is None`: an unknown drug has no INN either, but
        that is a hole in OUR vocabulary and the doctor must not be blamed for it.
        """
        return self.inn is None and self.brand is not None

    @property
    def unknown_head(self) -> bool:
        """The name is recognised neither as an INN nor as a brand — a hole in the
        vocabulary. Detectors are required to ignore such records."""
        return self.inn is None and self.brand is None


# --- Splitting the field into records -----------------------------------------


def _split_spans(text: str) -> list[tuple[int, int]]:
    """Record boundaries inside the field, in ORIGINAL offsets.

    Synthetic format: records separated by «;», the last one ending in a full stop. A
    semicolon INSIDE BRACKETS is not a separator (the shipped corpus has none, but
    «(Трихопол; Клион)» is a legitimate thing for a doctor to write and must not break us).

    Real format (reference): no «;» at all, records separated by newlines — but ONE record
    may wrap across several lines. A new record then starts only where the line looks like
    the start of a prescription: numbering, a dash, «Таб.», or a known drug name. That is a
    heuristic and it does make mistakes — see hole 3 in the module docstring.
    """
    if ";" in text:
        spans, start, depth = [], 0, 0
        for i, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == ";" and depth == 0:
                spans.append((start, i))
                start = i + 1
        spans.append((start, len(text)))
        return spans

    return _split_lines(text)


#: «+» between prescriptions (reference: «… до еды + 2.Кларитромицин(Клацид) 500 мг …»).
#: Applied only to the real format, where «;» is absent entirely.
RE_PLUS_SPLIT = re.compile(r"\s\+\s*")

#: How deep into a line a drug name may sit for the line to still count as the START of a
#: record rather than a wrap of the previous one. Twelve characters cover «Таб. », «1 »,
#: «пробиотик » — and do not reach the middle of a sentence.
_NAME_OFFSET_LIMIT = 12


def _looks_like_record_start(line: str) -> bool:
    """A line starts a new prescription iff a KNOWN drug name stands near its head.

    The name only, not the numbering: «20 минут до еды на 14 дней» is a wrap of the
    previous record and may well carry a bullet too. The cost of this rule is known: a drug
    missing from our vocabularies, sitting on its own line, is GLUED to the previous
    record. That is a deliberate trade — a false merge spoils the highlight, whereas a
    false split invents a phantom record with no drug in it, on which every detector fires.
    """
    match = RE_NAME.search(line.lstrip()[:80])
    return bool(match and match.start() <= _NAME_OFFSET_LIMIT)


def _split_lines(text: str) -> list[tuple[int, int]]:
    """Line-wise splitting with wrap merging — for the real format.

    A heuristic, and it errs: a standalone remark by the doctor («Возможен приём во время
    завтрака, обеда и ужина.») sticks to the previous prescription because it holds no drug
    name. For the highlight that is cosmetic; for the detectors it is not, because a
    foreign tail can bring a foreign duration with it.
    """
    spans: list[tuple[int, int]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\n\r")
        if body.strip() and not _is_header(body):
            if spans and not _looks_like_record_start(body):
                spans[-1] = (spans[-1][0], offset + len(body))  # a wrapped line
            else:
                spans.append((offset, offset + len(body)))
        offset += len(line)

    out: list[tuple[int, int]] = []
    for start, end in spans:
        cursor = start
        for match in RE_PLUS_SPLIT.finditer(text, start, end):
            out.append((cursor, match.start()))
            cursor = match.end()
        out.append((cursor, end))
    return out


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Strip whitespace, the field-terminating full stop and leading numbering, WITHOUT
    losing the offsets."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] == ";"):
        end -= 1
    # A trailing full stop terminates the field, it is not part of the record. «1 мес.»
    # survives losing it: the duration regex accepts «мес» without the stop.
    while end > start and text[end - 1] == ".":
        end -= 1
        while end > start and text[end - 1].isspace():
            end -= 1
    # NOTE: `pattern.match(text, start)` does not move the `^` anchor to `start`, so the
    # regex is applied to the extracted substring and the offset is shifted by hand.
    lead = RE_LEAD_NOISE.match(text[start:end])
    if lead and lead.end() < end - start:
        start += lead.end()
    return start, end


# --- Parsing one record -------------------------------------------------------


def _claim_first(pattern: re.Pattern[str], raw: str, taken: list[bool]) -> str | None:
    """First match not overlapping anything already claimed; marks the range claimed."""
    for m in pattern.finditer(raw):
        if any(taken[m.start() : m.end()]):
            continue
        for i in range(m.start(), m.end()):
            taken[i] = True
        return raw[m.start() : m.end()].strip()
    return None


def _claim_timing(raw: str, taken: list[bool]) -> str | None:
    """Every intake-condition group; adjacent atoms merge, the meaningful one is returned.

    There can be several groups («…утром и вечером за 30 мин до еды») and ALL of them must
    be claimed, or the unclaimed remainder counts as lost text. What is RETURNED must be
    the group answering "when relative to food": a detector reading timing='утром' instead
    of 'за 30 мин до еды' has silently lost the meaning.
    """
    groups: list[tuple[int, int]] = []
    for m in RE_TIMING.finditer(raw):
        if any(taken[m.start() : m.end()]):
            continue
        if groups and raw[groups[-1][1] : m.start()].strip(" ,") == "":
            groups[-1] = (groups[-1][0], m.end())
        else:
            groups.append((m.start(), m.end()))
        for i in range(m.start(), m.end()):
            taken[i] = True
    if not groups:
        return None
    texts = [raw[a:b].strip() for a, b in groups]
    core = [t for t in texts if any(k in t.lower() for k in _TIMING_CORE)]
    return max(core or texts, key=len)


def _claim_names(raw: str, taken: list[bool]) -> tuple[str | None, str | None]:
    """The drug name: INN and/or brand — by vocabulary lookup, not by position.

    Returns `(None, None)` in two DIFFERENT situations, and the caller is required to tell
    them apart (`brand_only` versus `unknown_head`): either the record holds no name at
    all, or it holds one our vocabularies do not know. The second is a hole in the tool,
    not a defect in the protocol, and the doctor must not be blamed for it.
    """
    in_brackets: set[int] = set()
    for m in RE_BRACKET.finditer(raw):
        inner = m.group(1).strip()
        if inner and not _NOT_A_BRAND.search(inner):
            in_brackets.update(range(m.start(), m.end()))

    inn = inn_span = None
    brand = brand_span = None
    for m in RE_NAME.finditer(raw):
        key = normalize(m.group(0))
        bracketed = m.start() in in_brackets
        # An INN is never in brackets: by format, a bracket holds the trade name.
        if key in INN_TO_BRANDS and not bracketed and inn is None:
            inn, inn_span = m.group(0), (m.start(), m.end())
        elif key in BRAND_TO_INN and (brand is None or (bracketed and brand_span
                                      and brand_span[0] not in in_brackets)):
            brand, brand_span = m.group(0), (m.start(), m.end())

    for span in (inn_span, brand_span):
        if span:
            for i in range(*span):
                taken[i] = True
    # A bracket counts as fully parsed: an enumeration of synonyms «(Ребагит, Гастростат)»
    # is one slot, even though only the first brand is exposed.
    for m in RE_BRACKET.finditer(raw):
        inner = m.group(1).strip()
        if inner and not _NOT_A_BRAND.search(inner) and RE_NAME.search(inner):
            for i in range(m.start(), m.end()):
                taken[i] = True
    return inn, brand


def _slots(raw: str) -> tuple[dict[str, str | None], list[bool]]:
    """One record's slots plus the "this character was parsed" mask.

    The mask is returned because the lost-text metric MUST be computed from the same pass
    as the parse. Computing it by searching the string for the slot values would measure
    substring coincidence instead of the parser: text that was claimed but not exposed
    («по 1 таб», «внутрь», the second brand in brackets) would count as lost.
    """
    taken = [False] * len(raw)

    # The order is critical. Frequency first: it contains both a digit and the word
    # «день», and without claiming it «1 раз в день» would fall apart into a dose and a
    # duration.
    frequency = _claim_first(RE_FREQUENCY, raw, taken)
    if frequency is None:
        frequency = _claim_first(RE_WORD_FREQUENCY, raw, taken)
    dose = _claim_first(RE_DOSE_STRENGTH, raw, taken)
    count = _claim_first(RE_DOSE_COUNT, raw, taken)  # «по 1 таб» — claim it regardless
    _claim_first(RE_ROUTE, raw, taken)
    timing = _claim_timing(raw, taken)
    duration = _claim_first(RE_DURATION, raw, taken)
    form = _claim_first(RE_FORM, raw, taken)
    inn, brand = _claim_names(raw, taken)

    return (
        {
            "inn": inn,
            "brand": brand,
            "form": form,
            "dose": dose or count,
            "frequency": frequency,
            "timing": timing,
            "duration": duration,
        },
        taken,
    )


def parse_prescriptions(text: str) -> list[DrugEntry]:
    """Split the therapy field into prescriptions.

    `span` holds the EXACT offsets of `raw` inside `text`, because the engine highlights
    the defect in the protocol itself: the invariant `text[a:b] == entry.raw` is mandatory
    and is what makes a product `Anchor` constructible without re-searching the string.
    """
    entries: list[DrugEntry] = []
    for start, end in _split_spans(text):
        start, end = _trim(text, start, end)
        raw = text[start:end]
        if not raw or not re.search(r"[A-Za-zА-Яа-яЁё]", raw):
            continue
        fields, _ = _slots(raw)
        entries.append(DrugEntry(raw=raw, span=(start, end), **fields))  # type: ignore[arg-type]
    return entries


def uncovered(entry: DrugEntry) -> list[str]:
    """Fragments of a record that landed in no slot.

    The headline quality indicator for the parse, and the reason it is exposed: a silently
    lost fragment is a future false positive. Nothing in the product path calls this — it
    is for diagnostics and for the tests that watch parse coverage.
    """
    _, taken = _slots(entry.raw)
    chunks, buffer = [], ""
    for ch, is_taken in zip(entry.raw, taken):
        if is_taken or ch in " ,.;:()-—–+/\n\t":
            if buffer.strip():
                chunks.append(buffer.strip())
            buffer = ""
        else:
            buffer += ch
    if buffer.strip():
        chunks.append(buffer.strip())
    return chunks


__all__ = [
    "ACTION_OF",
    "BRAND_TO_INN",
    "CLASS_DUPLICATES_ALLOWED",
    "CRITERION_LABEL",
    "DELIBERATELY_NOT_DUPLICATION",
    "DISPUTED_MEMBERS",
    "DRUG_CLASS",
    "DOSE_UNITS_OBSERVED",
    "DURATION_UNITS_OBSERVED",
    "FIELD_ID",
    "FORMS_OBSERVED",
    "FREQUENCY_OBSERVED",
    "HOMEOPATHIC",
    "HOMEOPATHIC_EXTRA",
    "INN_TO_BRANDS",
    "NOT_HOMEOPATHIC",
    "RE_HOMEOPATHIC",
    "RE_NAME",
    "RE_NOT_HOMEOPATHIC",
    "DrugEntry",
    "normalize",
    "parse_prescriptions",
    "uncovered",
]
