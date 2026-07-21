"""The heavy-tier engine — the stand-in for the future LLM.

======================================================================================
FOR THE AI TEAM — what to replace and what to honour
======================================================================================

REPLACE: this entire module. `StubHeavyEngine` fakes clinical reasoning with a hand-built
concept map; you will do it with a model. Nothing outside this file knows how the
findings are produced.

HONOUR the `QualityEngine` protocol from `protocol_quality.contracts`:

    name: str            stable engine identifier, recorded in report provenance
    version: str
    tier: TierId         must be "heavy"
    analyze(protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]

and these rules, which the registry enforces at the boundary but which your engine
should satisfy on its own:

  * emit ONLY `code` values present in `dictionary.defects`. The vocabulary is CLOSED.
    A model that invents "MED-007" has its finding dropped, not accepted.
  * copy `criterion_id` and `severity` from the matching `DefectDef` — never decide them
    yourself, so one code always weighs the same wherever it was reported.
  * set `tier="heavy"`, and emit ids unique within one run.
  * `message` is the protocol-SPECIFIC phrasing shown to the specialist; the generic
    wording is already in the dictionary `label`. Do not just repeat the label.
  * an `Anchor` must satisfy `resolve_path(values, anchor.field_id)[start:end] ==
    quote`. Build it with `anchors.make_anchor`, which computes real offsets, and pass
    `anchor=None` when the finding is about an ABSENCE. A highlight on the wrong span is
    worse than no highlight.
  * return `[]` for "nothing found". Do not raise for an ordinary clean protocol.
  * do not mutate `protocol` or `dictionary`.
  * be deterministic for a given (protocol, dictionary) pair as far as the technique
    allows. Seed any sampling from the protocol's content hash — never from the clock,
    never from an unseeded RNG. A score that changes when nothing changed destroys the
    fresh/stale mechanism the whole two-tier UX rests on.

Register your engine in `protocol_quality.registry.ENGINE_REGISTRY` and select it with
`BEGOOD_HEAVY_ENGINE`.

======================================================================================

What this stub does in the meantime: cross-field reasoning the light tier structurally
cannot do. The light tier asks "is this cell filled in?"; the heavy tier asks "does the
diagnosis follow from the complaints, does the therapy follow from the diagnosis, do
these two drugs belong in the same prescription". It answers with a small closed concept
map rather than a model, which makes it fully deterministic and fast enough that the
simulated latency below is the only thing you wait for.

That sleep is deliberate. The two-tier UX — light findings appearing as you type, heavy
findings arriving on blur and on «Проверить» — is only visibly real if the heavy tier
actually takes a moment. Configure it with `BEGOOD_HEAVY_LATENCY_MS` (default 400) and
set it to 0 in tests that do not care.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from typing import Any, Iterable, Mapping, Sequence

from protocol_quality.anchors import make_anchor
from protocol_quality.contracts import Anchor, Defect, Dictionary, ProtocolDoc, TierId

TIER: TierId = "heavy"

DEFAULT_LATENCY_MS = 400


def heavy_latency_ms() -> int:
    """Simulated model latency, read from the environment AT CALL TIME.

    A reader function rather than a constant so a test or a shell wrapper can set
    `BEGOOD_HEAVY_LATENCY_MS=0` and be obeyed, instead of losing to import order.
    Anything unparseable falls back to the default: a typo in an env var must not take
    the tier down.
    """
    raw = os.environ.get("BEGOOD_HEAVY_LATENCY_MS", "").strip()
    if not raw:
        return DEFAULT_LATENCY_MS
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_LATENCY_MS


# --- Clinical concept map -----------------------------------------------------
# A deliberately small, legible stand-in for medical knowledge. Each concept lists the
# vocabulary that names it in a DIAGNOSIS, the complaints that would SUPPORT it, and the
# ICD-10 chapters it lives in. Substring matching throughout, so Russian inflection is
# handled by matching stems ("гипертониче" covers "гипертоническая"/"гипертонической").

_CONCEPTS: dict[str, dict[str, Any]] = {
    "hypertension": {
        "label": "артериальная гипертензия",
        "diagnosis": ("гипертониче", "гипертенз", "гипертони"),
        "icd10": ("I10", "I11", "I12", "I13", "I15"),
        "complaints": (
            "давлен", "головн", "головокруж", "мушк", "шум в ушах", "затылоч",
            "тяжест в голов", "мелькан",
        ),
    },
    "diabetes": {
        "label": "сахарный диабет",
        "diagnosis": ("диабет",),
        "icd10": ("E10", "E11", "E12", "E13", "E14"),
        "complaints": ("жажд", "сухост во рту", "полиур", "мочеиспуск", "похуден", "зуд"),
    },
    "respiratory_infection": {
        "label": "инфекция дыхательных путей",
        "diagnosis": ("орви", "бронхит", "пневмон", "фарингит", "тонзиллит", "ларингит", "ринит"),
        "icd10": ("J00", "J01", "J02", "J03", "J04", "J06", "J18", "J20", "J40", "J44"),
        "complaints": ("кашел", "температур", "горл", "насморк", "озноб", "одышк", "слабост", "лихорад"),
    },
    "gastritis": {
        "label": "заболевание желудка",
        "diagnosis": ("гастрит", "язв", "гастродуоден", "рефлюкс", "гэрб"),
        "icd10": ("K21", "K25", "K26", "K27", "K29"),
        "complaints": ("живот", "изжог", "тошнот", "эпигастр", "отрыжк", "рвот", "аппетит"),
    },
    "dorsopathy": {
        "label": "заболевание позвоночника",
        "diagnosis": ("остеохондроз", "дорсопат", "радикулопат", "протруз", "грыж диск", "люмбалг"),
        "icd10": ("M42", "M50", "M51", "M53", "M54"),
        "complaints": ("спин", "поясниц", "шея", "ше", "прострел", "онемен", "иррадиир", "боль в спине"),
    },
    "ihd": {
        "label": "ишемическая болезнь сердца",
        "diagnosis": ("ишемическая болезн", "стенокард", "ибс", "инфаркт"),
        "icd10": ("I20", "I21", "I24", "I25"),
        "complaints": ("за грудин", "загрудин", "боль в сердц", "одышк", "нагрузк", "сердцебиен"),
    },
}

#: Drug -> the therapeutic area it belongs to. Stems again, so a trade name suffix does
#: not break the match.
_DRUG_AREAS: dict[str, str] = {
    "периндоприл": "cardio", "эналаприл": "cardio", "лизиноприл": "cardio",
    "рамиприл": "cardio", "каптоприл": "cardio", "лозартан": "cardio",
    "валсартан": "cardio", "амлодипин": "cardio", "бисопролол": "cardio",
    "метопролол": "cardio", "небиволол": "cardio", "индапамид": "cardio",
    "гидрохлортиазид": "cardio", "спиронолактон": "cardio", "верошпирон": "cardio",
    "торасемид": "cardio", "фуросемид": "cardio", "аторвастатин": "cardio",
    "розувастатин": "cardio", "симвастатин": "cardio", "нитроглицерин": "cardio",
    "изосорбид": "cardio", "варфарин": "cardio", "ривароксабан": "cardio",
    "метформин": "metabolic", "гликлазид": "metabolic", "эмпаглифлозин": "metabolic",
    "дапаглифлозин": "metabolic", "инсулин": "metabolic", "левотироксин": "metabolic",
    "амоксициллин": "infection", "азитромицин": "infection", "кларитромицин": "infection",
    "цефтриаксон": "infection", "цефиксим": "infection", "левофлоксацин": "infection",
    "джозамицин": "infection", "осельтамивир": "infection",
    "ибупрофен": "pain", "диклофенак": "pain", "кеторолак": "pain",
    "нимесулид": "pain", "мелоксикам": "pain", "парацетамол": "pain",
    "ацетилсалицилов": "pain", "аспирин": "pain",
    "омепразол": "gastro", "пантопразол": "gastro", "эзомепразол": "gastro",
    "ребамипид": "gastro", "де-нол": "gastro", "висмут": "gastro",
    "сальбутамол": "respiratory", "будесонид": "respiratory", "амброксол": "respiratory",
    "ацетилцистеин": "respiratory", "беклометазон": "respiratory",
}

#: Diagnosis concept -> therapeutic areas that are plausible in that protocol.
#:
#: Generous on purpose. The finding this drives (MED-005) accuses a doctor of prescribing
#: the wrong drug, which is the most expensive kind of false positive in the product: one
#: wrong red chip and the specialist stops trusting the panel. Analgesia and
#: gastroprotection are therefore allowed almost everywhere as legitimate adjuncts, and
#: the check fires only when the mismatch is unambiguous — an antibiotic in a
#: hypertension protocol, say.
_COMPATIBLE_AREAS: dict[str, frozenset[str]] = {
    "hypertension": frozenset({"cardio", "metabolic", "pain", "gastro"}),
    "diabetes": frozenset({"metabolic", "cardio", "pain", "gastro"}),
    "respiratory_infection": frozenset({"infection", "respiratory", "pain", "gastro"}),
    "gastritis": frozenset({"gastro", "infection", "pain"}),
    "dorsopathy": frozenset({"pain", "gastro"}),
    "ihd": frozenset({"cardio", "metabolic", "pain", "gastro"}),
}

#: Interaction pairs: (group A, group B, clinical consequence). Order-independent.
_INTERACTIONS: tuple[tuple[tuple[str, ...], tuple[str, ...], str], ...] = (
    (
        ("периндоприл", "эналаприл", "лизиноприл", "рамиприл", "каптоприл", "лозартан", "валсартан"),
        ("спиронолактон", "верошпирон", "эплеренон"),
        "риск гиперкалиемии — требуется контроль калия и креатинина",
    ),
    (
        ("варфарин", "ривароксабан"),
        ("ацетилсалицилов", "аспирин", "ибупрофен", "диклофенак", "кеторолак", "нимесулид"),
        "повышенный риск кровотечения",
    ),
    (
        ("кларитромицин", "эритромицин"),
        ("аторвастатин", "симвастатин"),
        "риск миопатии и рабдомиолиза",
    ),
    (
        ("ибупрофен", "диклофенак", "кеторолак", "нимесулид", "мелоксикам"),
        ("периндоприл", "эналаприл", "лизиноприл", "рамиприл", "индапамид", "торасемид", "фуросемид"),
        "снижение гипотензивного эффекта и риск нарушения функции почек",
    ),
)

#: Temporal phrasings that name no term. The light tier only asks whether ANY temporal
#: marker is present; judging that "довольно давно" is not an answer is this tier's job.
_VAGUE_TEMPORAL = (
    "довольно давно", "очень давно", "давно", "много лет назад", "с давних пор",
    "точную давность", "затрудняется", "не помнит", "около того",
)

#: Symptom timing and course, in complaints.
_DYNAMICS_MARKERS = (
    "год", "лет", "мес", "недел", "дн", "сут", "час", "в течение", "впервые",
    "назад", "периодическ", "постоянн", "нараста", "усилив", "усилил", "ухудш",
    "приступ", "эпизод", "внезапн", "постепенн", "давн",
)

#: Evidence that prior treatment and its result were recorded.
_PRIOR_TREATMENT_MARKERS = (
    "принимал", "лечил", "терапи", "препарат", "эффект", "обраща", "получал",
    "назначал", "оперир", "госпитализ", "без эффекта", "с эффектом",
)

#: Rationales that state a category instead of a reason.
_GENERIC_RATIONALES = (
    "по показаниям", "по стандарту", "планово", "плановое", "рутинно",
    "по протоколу", "по назначению", "для уточнения", "обследование",
)

#: A rationale longer than this is assumed to say something, even if it opens with a
#: generic phrase.
MAX_GENERIC_RATIONALE_CHARS = 28

#: Complaint region -> the vocabulary an objective status must use to have examined it.
_REGIONS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("живот", ("живот", "брюшн", "пальпац", "эпигастр", "печен"), "живота"),
    ("горл", ("зев", "миндал", "глотк", "ротоглотк", "гипереми"), "ротоглотки"),
    ("сустав", ("сустав", "конечност", "движени", "объём движ", "объем движ"), "суставов"),
    ("сып", ("кожн", "кожа", "высыпан", "сыпь", "элемент"), "кожных покровов"),
    ("поясниц", ("поясничн", "поколачиван", "позвоночник", "паравертебр"), "поясничной области"),
    ("кашел", ("дыхан", "лёгк", "легк", "хрип", "аускульт", "перкут"), "органов дыхания"),
)

#: Complaints that assert fever.
_FEVER_MARKERS = ("температур", "лихорад", "жар", "озноб", "субфебрил")

_TEMPERATURE_RE = re.compile(r"(\d{2})[.,](\d)")


# --- Value access -------------------------------------------------------------
# Duplicated from `light.checks` on purpose. This module is the one the AI team throws
# away and rewrites; making it import light-tier internals would hand them a dependency
# on code they have nothing to do with, in exchange for saving twenty lines.


def _text(values: Mapping[str, Any], field_id: str) -> str:
    value = values.get(field_id)
    return value if isinstance(value, str) else ""


def _rows(values: Mapping[str, Any], field_id: str) -> list[dict[str, str]]:
    value = values.get(field_id)
    if not isinstance(value, Sequence) or isinstance(value, str):
        return []
    return [
        {k: v for k, v in row.items() if isinstance(v, str)}
        for row in value
        if isinstance(row, Mapping)
    ]


def _first_match(haystack: str, needles: Iterable[str]) -> str | None:
    """The needle that occurs EARLIEST in `haystack`, or `None`.

    Earliest rather than longest, because the anchor built from this is what the doctor
    sees highlighted and reading order is what they expect: in "отмечает довольно давно,
    точную давность назвать затрудняется" the finding is about "довольно давно", not
    about the later admission. Length breaks a tie at the same offset, so "довольно
    давно" still wins over the "давно" nested inside it rather than highlighting its tail.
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


def _has_any(haystack: str, needles: Iterable[str]) -> bool:
    lowered = haystack.lower()
    return any(needle in lowered for needle in needles)


def _quote_at(text: str, needle: str) -> str:
    """The substring as the doctor actually wrote it, casing included."""
    index = text.lower().find(needle.lower())
    return text[index : index + len(needle)] if index >= 0 else needle


def _content_hash(values: Mapping[str, Any]) -> str:
    """Stable hash of the protocol's values.

    Canonicalised exactly as `webapp.store.content_hash` does — sorted keys, no
    insignificant whitespace — so the two never disagree about what "the same text"
    means. Duplicated rather than imported because `protocol_quality` deliberately knows
    nothing about the web layer.
    """
    canonical = json.dumps(values, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# --- Findings -----------------------------------------------------------------


def _diagnosis_concepts(diagnosis: str, icd10: str) -> list[str]:
    """Concepts named by the diagnosis wording or its ICD-10 code."""
    lowered = diagnosis.lower()
    code = icd10.strip().upper()
    found: list[str] = []
    for concept_id, concept in _CONCEPTS.items():
        by_text = any(marker in lowered for marker in concept["diagnosis"])
        by_code = any(code.startswith(prefix) for prefix in concept["icd10"]) if code else False
        if by_text or by_code:
            found.append(concept_id)
    return found


def _drug_area(drug: str) -> str | None:
    lowered = drug.lower()
    for stem, area in _DRUG_AREAS.items():
        if stem in lowered:
            return area
    return None


class StubHeavyEngine:
    """Deterministic stand-in for the LLM tier.

    Every finding below is cross-field: it needs two or more sections of the protocol to
    be true at once, which is precisely what the light tier cannot see one field at a
    time. Determinism comes from the rules themselves being pure functions of the values;
    the content-seeded RNG only chooses among interchangeable phrasings and jitters the
    simulated latency, so the same protocol always yields the same findings with the same
    ids.
    """

    name = "stub-heavy"
    version = "1.0.0"
    tier: TierId = "heavy"

    def analyze(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        values: Mapping[str, Any] = protocol.values or {}
        content = _content_hash(values)
        rng = random.Random(int(content[:16], 16))

        self._simulate_latency(rng)

        defects: list[Defect] = []
        for producer in (
            self._diagnosis_vs_complaints,
            self._therapy_for_diagnosis,
            self._drug_vs_diagnosis,
            self._drug_interactions,
            self._generic_rationales,
            self._duplicate_instrumental,
            self._symptom_dynamics,
            self._vague_onset,
            self._prior_treatment,
            self._local_status,
            self._fever_without_temperature,
        ):
            defects.extend(producer(values, dictionary, rng))
        return defects

    # --- Infrastructure -------------------------------------------------------

    def _simulate_latency(self, rng: random.Random) -> None:
        """Sleep for roughly the configured latency, jittered from the content seed.

        Jittered so the demo does not look like a fixed `sleep`, seeded so the jitter is
        still reproducible for a given protocol.
        """
        budget = heavy_latency_ms()
        if budget <= 0:
            return
        time.sleep(budget * (0.85 + 0.3 * rng.random()) / 1000.0)

    def _finding(
        self,
        dictionary: Dictionary,
        code: str,
        message: str,
        *,
        anchor: Anchor | None = None,
        data: Mapping[str, Any] | None = None,
        discriminator: str = "",
    ) -> Defect:
        """Build a `Defect` from a dictionary code.

        `criterion_id` and `severity` come from the dictionary definition, never from the
        caller — one code always weighs the same. The id is derived from the finding's
        content so an unchanged protocol re-analyses to byte-identical ids, which keeps
        UI keys stable and collapses genuine duplicates.
        """
        definition = next((d for d in dictionary.defects if d.code == code), None)
        if definition is None:
            raise KeyError(f"Код дефекта «{code}» отсутствует в словаре")

        digest = hashlib.sha1(
            f"{TIER}|{code}|{discriminator}".encode("utf-8")
        ).hexdigest()[:8]

        return Defect(
            id=f"h-{code.lower()}-{digest}",
            code=code,
            criterion_id=definition.criterion_id,
            severity=definition.severity,
            tier=TIER,
            message=message,
            anchor=anchor,
            data=dict(data or {}),
        )

    # --- Diagnosis vs complaints ----------------------------------------------

    def _diagnosis_vs_complaints(
        self, values: Mapping[str, Any], dictionary: Dictionary, rng: random.Random
    ) -> list[Defect]:
        diagnosis = _text(values, "diagnosis_text").strip()
        complaints = _text(values, "complaints_text")
        if not diagnosis or not complaints.strip():
            return []  # The light tier owns both empty cases.

        concepts = _diagnosis_concepts(diagnosis, _text(values, "icd10_code"))
        if not concepts:
            return []  # Unrecognised nosology: say nothing rather than guess.

        # Supported if ANY named concept finds its complaints. A protocol carrying two
        # diagnoses need only substantiate one of them here.
        for concept_id in concepts:
            if _has_any(complaints, _CONCEPTS[concept_id]["complaints"]):
                return []

        labels = ", ".join(_CONCEPTS[c]["label"] for c in concepts)
        expected = ", ".join(_CONCEPTS[concepts[0]]["complaints"][:4])
        return [
            self._finding(
                dictionary,
                "DIA-003",
                f"Диагноз ({labels}) не подтверждён жалобами: в разделе «Жалобы» нет "
                f"ни одного характерного симптома (ожидались, например: {expected}).",
                anchor=make_anchor(values, "diagnosis_text", diagnosis),
                data={"concepts": concepts, "diagnosis": diagnosis},
                discriminator=f"diagnosis_vs_complaints|{'|'.join(concepts)}",
            )
        ]

    # --- Therapy --------------------------------------------------------------

    def _therapy_for_diagnosis(
        self, values: Mapping[str, Any], dictionary: Dictionary, rng: random.Random
    ) -> list[Defect]:
        diagnosis = _text(values, "diagnosis_text").strip()
        if not diagnosis:
            return []
        if any(row.get("drug", "").strip() for row in _rows(values, "medications_list")):
            return []
        if _text(values, "recommendations_text").strip():
            # Non-drug management may well be the whole plan, so the wording credits
            # what is there instead of implying the doctor left the visit empty.
            note = " Даны только немедикаментозные рекомендации."
        else:
            note = ""
        return [
            self._finding(
                dictionary,
                "MED-004",
                f"При установленном диагнозе «{diagnosis}» медикаментозная терапия не "
                f"назначена.{note}",
                data={"diagnosis": diagnosis},
                discriminator="therapy_for_diagnosis",
            )
        ]

    def _drug_vs_diagnosis(
        self, values: Mapping[str, Any], dictionary: Dictionary, rng: random.Random
    ) -> list[Defect]:
        concepts = _diagnosis_concepts(
            _text(values, "diagnosis_text"), _text(values, "icd10_code")
        )
        if not concepts:
            return []

        allowed: set[str] = set()
        for concept_id in concepts:
            allowed |= _COMPATIBLE_AREAS.get(concept_id, frozenset())
        if not allowed:
            return []

        labels = ", ".join(_CONCEPTS[c]["label"] for c in concepts)

        recognised: list[tuple[int, str, str]] = []
        for index, row in enumerate(_rows(values, "medications_list")):
            drug = row.get("drug", "").strip()
            if not drug:
                continue
            area = _drug_area(drug)
            if area is not None:
                recognised.append((index, drug, area))

        mismatched = [item for item in recognised if item[2] not in allowed]

        # If MOST of the prescription mismatches, the likely explanation is a comorbidity
        # the doctor did not write into `diagnosis_text` — a patient treated for acute
        # gastritis today still takes their three antihypertensives. Accusing each of
        # those drugs of not matching the diagnosis would fire three red chips at a
        # doctor who did nothing wrong, and MED-005 zeroes the heaviest criterion of the
        # seven. So this fires only when the mismatch is a strict MINORITY: one
        # antibiotic among the cardiac drugs is a real question, whereas the whole
        # prescription pointing elsewhere is a question about the diagnosis field
        # instead, and one this stub is not equipped to ask.
        if not mismatched or len(mismatched) * 2 > len(recognised):
            return []

        defects: list[Defect] = []
        for index, drug, area in mismatched:
            defects.append(
                self._finding(
                    dictionary,
                    "MED-005",
                    f"Препарат «{drug}» не соответствует установленному диагнозу "
                    f"({labels}). Требуется обоснование назначения или уточнение "
                    f"сопутствующего диагноза.",
                    anchor=make_anchor(values, f"medications_list[{index}].drug", drug),
                    data={
                        "row_index": index,
                        "drug": drug,
                        "drug_area": area,
                        "diagnosis_concepts": concepts,
                    },
                    discriminator=f"drug_vs_diagnosis|{index}|{drug.lower()}",
                )
            )
        return defects

    def _drug_interactions(
        self, values: Mapping[str, Any], dictionary: Dictionary, rng: random.Random
    ) -> list[Defect]:
        rows = _rows(values, "medications_list")
        drugs = [(i, row.get("drug", "").strip()) for i, row in enumerate(rows)]
        drugs = [(i, d) for i, d in drugs if d]
        if len(drugs) < 2:
            return []

        defects: list[Defect] = []
        for group_a, group_b, consequence in _INTERACTIONS:
            hits_a = [(i, d) for i, d in drugs if _first_match(d, group_a)]
            hits_b = [(i, d) for i, d in drugs if _first_match(d, group_b)]
            for index_a, drug_a in hits_a:
                for index_b, drug_b in hits_b:
                    if index_a == index_b:
                        continue
                    # Anchor the later row: that is the one the doctor added last and is
                    # the one they are most likely to reconsider.
                    later_index, later_drug = max(
                        (index_a, drug_a), (index_b, drug_b), key=lambda pair: pair[0]
                    )
                    defects.append(
                        self._finding(
                            dictionary,
                            "MED-006",
                            f"Совместное назначение «{drug_a}» и «{drug_b}»: "
                            f"{consequence}.",
                            anchor=make_anchor(
                                values, f"medications_list[{later_index}].drug", later_drug
                            ),
                            data={
                                "drugs": [drug_a, drug_b],
                                "rows": sorted({index_a, index_b}),
                                "consequence": consequence,
                            },
                            discriminator=(
                                f"interaction|{min(index_a, index_b)}|"
                                f"{max(index_a, index_b)}|{consequence}"
                            ),
                        )
                    )
        return defects

    # --- Investigations -------------------------------------------------------

    def _generic_rationales(
        self, values: Mapping[str, Any], dictionary: Dictionary, rng: random.Random
    ) -> list[Defect]:
        """A stated reason that states nothing.

        Distinct from the light tier's check, which only asks whether the cell is empty.
        "по показаниям" fills the cell and answers nothing.
        """
        defects: list[Defect] = []
        for index, row in enumerate(_rows(values, "lab_tests")):
            test = row.get("test", "").strip()
            rationale = row.get("rationale", "").strip()
            if not test or not rationale or len(rationale) > MAX_GENERIC_RATIONALE_CHARS:
                continue
            phrase = _first_match(rationale, _GENERIC_RATIONALES)
            if phrase is None:
                continue
            quote = _quote_at(rationale, phrase)
            defects.append(
                self._finding(
                    dictionary,
                    "LAB-002",
                    f"Обоснование исследования «{test}» формально: «{rationale}» не "
                    f"объясняет, какой клинический вопрос решает назначение.",
                    anchor=make_anchor(values, f"lab_tests[{index}].rationale", quote),
                    data={"row_index": index, "test": test, "rationale": rationale},
                    discriminator=f"generic_rationale|lab|{index}",
                )
            )
        return defects

    def _duplicate_instrumental(
        self, values: Mapping[str, Any], dictionary: Dictionary, rng: random.Random
    ) -> list[Defect]:
        seen: dict[str, int] = {}
        defects: list[Defect] = []
        for index, row in enumerate(_rows(values, "instrumental_tests")):
            test = row.get("test", "").strip()
            if not test:
                continue
            key = " ".join(test.lower().split())
            first = seen.get(key)
            if first is None:
                seen[key] = index
                continue
            defects.append(
                self._finding(
                    dictionary,
                    "INS-004",
                    f"Исследование «{test}» назначено повторно (уже указано в строке "
                    f"{first + 1}). Требуется исключить дублирование.",
                    anchor=make_anchor(values, f"instrumental_tests[{index}].test", test),
                    data={"row_index": index, "first_row_index": first, "test": test},
                    discriminator=f"duplicate_instrumental|{first}|{index}",
                )
            )
        return defects

    # --- Narrative quality ----------------------------------------------------

    def _symptom_dynamics(
        self, values: Mapping[str, Any], dictionary: Dictionary, rng: random.Random
    ) -> list[Defect]:
        complaints = _text(values, "complaints_text")
        stripped = complaints.strip()
        if not stripped or _has_any(complaints, _DYNAMICS_MARKERS):
            return []
        opener = rng.choice(
            (
                "Для описанных жалоб не указаны длительность и динамика",
                "В жалобах не прослеживаются длительность и динамика симптомов",
            )
        )
        return [
            self._finding(
                dictionary,
                "CMP-003",
                f"{opener}: неясно, когда симптомы появились и как менялись со временем.",
                anchor=make_anchor(values, "complaints_text", stripped),
                data={"field": "complaints_text"},
                discriminator="symptom_dynamics",
            )
        ]

    def _vague_onset(
        self, values: Mapping[str, Any], dictionary: Dictionary, rng: random.Random
    ) -> list[Defect]:
        anamnesis = _text(values, "anamnesis_text")
        if not anamnesis.strip():
            return []
        phrase = _first_match(anamnesis, _VAGUE_TEMPORAL)
        if phrase is None:
            return []
        quote = _quote_at(anamnesis, phrase)
        return [
            self._finding(
                dictionary,
                "ANM-001",
                f"Давность заболевания не определена: формулировка «{quote}» не "
                f"позволяет оценить длительность анамнеза.",
                anchor=make_anchor(values, "anamnesis_text", quote),
                data={"vague_phrase": quote},
                discriminator=f"vague_onset|{phrase}",
            )
        ]

    def _prior_treatment(
        self, values: Mapping[str, Any], dictionary: Dictionary, rng: random.Random
    ) -> list[Defect]:
        anamnesis = _text(values, "anamnesis_text")
        if not anamnesis.strip() or _has_any(anamnesis, _PRIOR_TREATMENT_MARKERS):
            return []
        return [
            self._finding(
                dictionary,
                "ANM-003",
                "В анамнезе не описано предшествующее лечение и его результат: неясно, "
                "чем пациент лечился ранее и с каким эффектом.",
                data={"field": "anamnesis_text"},
                discriminator="prior_treatment",
            )
        ]

    def _local_status(
        self, values: Mapping[str, Any], dictionary: Dictionary, rng: random.Random
    ) -> list[Defect]:
        complaints = _text(values, "complaints_text")
        status = _text(values, "objective_status")
        if not complaints.strip() or not status.strip():
            return []

        defects: list[Defect] = []
        for trigger, markers, label in _REGIONS:
            if trigger not in complaints.lower():
                continue
            if _has_any(status, markers):
                continue
            quote = _quote_at(complaints, trigger)
            defects.append(
                self._finding(
                    dictionary,
                    "EXM-002",
                    f"Жалобы указывают на поражение {label}, но в объективном статусе "
                    f"локальный статус этой области не описан.",
                    anchor=make_anchor(values, "complaints_text", quote),
                    data={"region": label, "trigger": trigger},
                    discriminator=f"local_status|{trigger}",
                )
            )
        return defects

    def _fever_without_temperature(
        self, values: Mapping[str, Any], dictionary: Dictionary, rng: random.Random
    ) -> list[Defect]:
        complaints = _text(values, "complaints_text")
        if not _has_any(complaints, _FEVER_MARKERS):
            return []

        for index, row in enumerate(_rows(values, "vitals")):
            if "температур" not in row.get("indicator", "").lower():
                continue
            raw = row.get("value", "").strip()
            match = _TEMPERATURE_RE.search(raw)
            if match is None:
                continue
            celsius = float(f"{match.group(1)}.{match.group(2)}")
            if celsius >= 37.0:
                return []
            marker = _first_match(complaints, _FEVER_MARKERS) or "лихорадка"
            return [
                self._finding(
                    dictionary,
                    "CMP-004",
                    f"Жалоба на повышение температуры не согласуется с данными осмотра: "
                    f"зафиксировано {raw}. Требуется уточнить, когда измерялась "
                    f"температура и принимались ли жаропонижающие.",
                    anchor=make_anchor(values, f"vitals[{index}].value", raw),
                    data={"row_index": index, "temperature": celsius, "marker": marker},
                    discriminator=f"fever_mismatch|{index}",
                )
            ]
        return []


__all__ = ["DEFAULT_LATENCY_MS", "StubHeavyEngine", "heavy_latency_ms"]
