# Rulebook Heavy-Tier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move detection of the semantic + previously-memorized defects out of hardcoded synthetic-vocabulary rules into an operationalized NL rulebook the LLM applies per criterion, keeping only genuinely-portable rules deterministic — and prove it generalizes on the augmented train.

**Architecture:** Two existing tiers, new contents. `light-core` (new) runs only portable deterministic checks (presence, abbreviations, МКБ-10 map D03, под-вопросом D06, pediatric-age D18). `llm-heavy-rulebook` (new) drives all remaining codes from a reviewable NL rulebook injected into the existing per-criterion LLM prompt, with a confidence threshold and «подозрение» framing for judgment codes. Baselines `light-plus`/`llm-heavy-plus` stay registered untouched. Value is proven by an eval harness comparing old-vs-new across original train (floor), augmented train (generalization number), reference/9-real (qualitative).

**Tech Stack:** Python 3, `openpyxl` (dataset I/O), local Ollama `qwen3.5:9b` via `protocol_quality.heavy.llm_client`, pytest, `uv run`.

## Global Constraints

- Closed dictionary: 64 codes (D01–D62 + DS01/DS02), loaded from `data/dictionary.json`. An engine never invents a code; `registry.run_tier` conforms every defect to `DefectDef` (unknown dropped, severity/criterion overwritten). — verbatim invariant.
- `QualityEngine` contract: attributes `name`, `version`, `tier`; method `analyze(protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]`. Heavy engines additionally expose `analyze_with_client(protocol, dictionary, client) -> list[Defect]` to share one `llm.session` across a run.
- Engines selected via env: `BEGOOD_LIGHT_ENGINE`, `BEGOOD_HEAVY_ENGINE`, read at call time (not import).
- LLM calls: `think=False`, `temperature=0` (determinism for a human-in-the-loop expert). Empty section → `presence` rule owns it; the LLM is not called on an empty section.
- Baselines `light-plus` / `llm-heavy-plus` / `stub-*` must remain registered and behavior-unchanged — they are the measurement reference line.
- Dataset not shipped with code; scripts must exit cleanly if `data/dataset/*.xlsx` is absent.
- Run everything through `.venv/bin/python` (or `uv run python`).

---

## Ownership map (locks the light/heavy split)

Deterministic codes **owned by `light-core`** (excluded from the rulebook vocabulary, except D18 — see Task 5.0):

| family | codes | source module |
|---|---|---|
| presence (empty section) | D09, D11, D34, D41, D48, D53, D58 | `light/presence.py` |
| abbreviations (lexical) | D39, D61 | `light/abbreviations.py` |
| section abbreviations (lexical) | D05, D50 | `rag/cr_rules.py::SectionAbbrevCheck` |
| diagnosis structure | D03 (МКБ map), D06 (под-вопросом) | `light/diagnosis.py` |
| pediatric contraindication | D18 (age branch only; adult branch stays LLM) | new `AgeContraindicationCheck` |

Everything else (≈50 codes) → `llm-heavy-rulebook`. **Stripped** (dropped from light): `MedicationsCheck` (mined block-sets), `CompletenessCheck` (formal), `StandardRulesCheck` D52/D54/D57 (онкомаркер/off-profile), `CrRulesCheck` D04 (axes).

---

## Phase 0 — Baseline snapshot

### Task 0: Freeze old-engine numbers on all three sets

**Files:**
- Create: `scripts/eval_compare.py`
- Create: `docs/rag_baseline_snapshot.md` (numbers table, committed)

**Interfaces:**
- Produces: `eval_pair(light_name, heavy_name, file, split, *, use_heavy=False, limit=0) -> dict` returning `{"f1","precision","recall","tp","fp","fn","status_acc","mae","level_acc","per_criterion","per_defect"}`.

- [ ] **Step 1: Write `eval_compare.py`** — a harness that loads `data/dictionary.json`, resolves a light engine by name via `registry`, optionally a heavy engine, runs them over a given xlsx/split, dedups defects by code, scores via `protocol_quality.scoring.score_criteria` + `resolve_band`, and prints §11 metrics. Reuse the exact metric math from [scripts/evaluate_train.py](../../../scripts/evaluate_train.py) (`parse_defects`, `parse_statuses`, TP/FP/FN as set ops, P/R/F1, status accuracy, MAE, level accuracy). Add `--file` (default `data/dataset/dataset.xlsx`), `--split`, `--light`, `--heavy` (optional), `--limit`. When `--heavy` is set, open one `llm_client.session` and call `analyze_with_client` per protocol; dedup by code across tiers.

- [ ] **Step 2: Run light-only baselines (fast, deterministic)**

Run:
```bash
BEGOOD_LIGHT_ENGINE=light-plus .venv/bin/python scripts/eval_compare.py --file data/dataset/dataset.xlsx --split train --light light-plus
BEGOOD_LIGHT_ENGINE=light-plus .venv/bin/python scripts/eval_compare.py --file data/dataset/dataset_augmented_v2.xlsx --split train --light light-plus
```
Expected (already measured — this is the regression reference): original train F1≈0.938 R≈0.915; augmented train F1≈0.623 R≈0.531.

- [ ] **Step 3: Record numbers in `docs/rag_baseline_snapshot.md` and commit**

```bash
git add scripts/eval_compare.py docs/rag_baseline_snapshot.md
git commit -m "eval: харнесс сравнения пар движков + базовый снапшот (old)"
```

---

## Phase 1 — `light-core` (deterministic, TDD)

### Task 1.1: `AgeContraindicationCheck` — carve pediatric D18 out of `standard_rules`

**Files:**
- Create: `protocol_quality/light/age_contra.py`
- Test: `tests/test_age_contra.py`

**Interfaces:**
- Produces: `class AgeContraindicationCheck` with `name = "age_contra"` and `run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]`. Emits only `D18` for a drug whose INN has a minimum-age threshold above the patient's age. Reuses `protocol_quality.light.meds_vocab.parse_prescriptions` and copies `_AGE_MIN_BY_INN` + `_is_child`/`_age_threshold` from `rag/standard_rules.py` (lines ~121, ~168, ~355) so the memorized siblings (D52/D54/D57) are left behind.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_age_contra.py
from protocol_quality.dictionary import load_dictionary
from protocol_quality.contracts import ProtocolDoc
from protocol_quality.light.age_contra import AgeContraindicationCheck
from pathlib import Path

DICT = load_dictionary(Path("data/dictionary.json"))

def _doc(age, meds):
    return ProtocolDoc(id="t", title="t", created_at="x", updated_at="x",
                       values={"age": age, "medications": meds, "main_diagnosis": "Гастрит", "icd10": "K29.3"})

def test_child_amoxicillin_flags_d18():
    doc = _doc("4", "Амоксициллин 500 мг 2 раза в день 7 дней")
    codes = [d.code for d in AgeContraindicationCheck().run(doc, DICT)]
    assert codes == ["D18"]

def test_adult_amoxicillin_no_flag():
    doc = _doc("41", "Амоксициллин 500 мг 2 раза в день 7 дней")
    assert AgeContraindicationCheck().run(doc, DICT) == []

def test_no_age_no_flag():
    doc = _doc("", "Амоксициллин 500 мг 2 раза в день 7 дней")
    assert AgeContraindicationCheck().run(doc, DICT) == []
```

- [ ] **Step 2: Run test to verify it fails** — `.venv/bin/python -m pytest tests/test_age_contra.py -v` → FAIL (module not found).

- [ ] **Step 3: Implement `age_contra.py`** — copy the `_AGE_MIN_BY_INN` dict, `_is_child`, `_age_threshold`, and the D18-age branch of `_medications` from `standard_rules.py`; drop everything lab/instrumental/off-profile. Build the `Defect` the same way `standard_rules._finding` does (severity/criterion from `DefectDef`, anchor on the drug name).

- [ ] **Step 4: Run test to verify it passes** — `pytest tests/test_age_contra.py -v` → PASS.

- [ ] **Step 5: Commit** — `git add protocol_quality/light/age_contra.py tests/test_age_contra.py && git commit -m "light: AgeContraindicationCheck (детский D18, вынут из standard_rules)"`

### Task 1.2: `LightCoreEngine` composite + registry

**Files:**
- Modify: `protocol_quality/rag/engines.py` (add `LightCoreEngine`) or new `protocol_quality/light/core_engine.py` — put it next to `LightPlusEngine` in `engines.py` to follow the existing composite pattern.
- Modify: `protocol_quality/registry.py:ENGINE_REGISTRY` (register instance)
- Test: `tests/test_light_core.py`

**Interfaces:**
- Consumes: `StubLightEngine(checks=...)`, `CHECK_REGISTRY` members `PresenceCheck`, `AbbreviationsCheck`, `DiagnosisCheck`; `SectionAbbrevCheck` from `rag/cr_rules.py`; `AgeContraindicationCheck` (Task 1.1).
- Produces: `class LightCoreEngine(StubLightEngine)` with `name = "light-core"`, `tier = "light"`; `LIGHT_CORE_CODES: frozenset[str]` = the 13 owned codes (used by Task 5.0 to build the rulebook exclusion).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_light_core.py
from pathlib import Path
from protocol_quality.dictionary import load_dictionary
from protocol_quality.contracts import ProtocolDoc
from protocol_quality import registry
from protocol_quality.rag.engines import LightCoreEngine, LIGHT_CORE_CODES

DICT = load_dictionary(Path("data/dictionary.json"))
PORTABLE = {"D09","D11","D34","D41","D48","D53","D58","D39","D61","D05","D50","D03","D06","D18"}

def test_light_core_registered():
    assert registry.resolve_engine("light", "light-core").name == "light-core"

def test_light_core_only_emits_portable_codes():
    # A protocol engineered to trip memorized rules (онкомаркеры, no-dose drug) must NOT
    # yield D52/D20/D24/... from light-core — those now belong to the rulebook.
    doc = ProtocolDoc(id="t", title="t", created_at="x", updated_at="x", values={
        "complaints": "На боль", "anamnesis": "Жалобы 3 дня", "examination": "Сост. удовл.",
        "main_diagnosis": "Гастрит?", "icd10": "K29.3",
        "lab": "онкомаркеры СА 19-9, РЭА", "instrumental": "УЗИ щитовидной железы",
        "medications": "Париет 1 раз в день", "age": "41", "sex": "М"})
    codes = {d.code for d in LightCoreEngine().analyze(doc, DICT)}
    assert codes <= PORTABLE, f"light-core leaked non-portable codes: {codes - PORTABLE}"

def test_light_core_codes_constant_matches_ownership():
    assert LIGHT_CORE_CODES == {"D09","D11","D34","D41","D48","D53","D58",
                                "D39","D61","D05","D50","D03","D06"}  # D18 shared, not excluded
```

- [ ] **Step 2: Run test to verify it fails** — `pytest tests/test_light_core.py -v` → FAIL (import error / not registered).

- [ ] **Step 3: Implement `LightCoreEngine`** in `engines.py`:

```python
class LightCoreEngine(StubLightEngine):
    """Только переносимые детерминированные проверки: presence + сокращения + МКБ/под-вопросом
    + детский возраст. Всё «намайненное» на синтетику ушло в rulebook тяжёлого тира."""
    name = "light-core"
    version = "1.0.0"
    tier: TierId = "light"

    def __init__(self) -> None:
        from protocol_quality.light.checks import (
            PresenceCheck, AbbreviationsCheck, DiagnosisCheck,
        )
        from protocol_quality.rag.cr_rules import SectionAbbrevCheck
        from protocol_quality.light.age_contra import AgeContraindicationCheck
        super().__init__(checks=(
            PresenceCheck(), AbbreviationsCheck(), DiagnosisCheck(),
            SectionAbbrevCheck(is_absent=_gate), AgeContraindicationCheck(),
        ))

LIGHT_CORE_CODES: frozenset[str] = frozenset({
    "D09","D11","D34","D41","D48","D53","D58","D39","D61","D05","D50","D03","D06",
})
```
Register in `registry.py`: add `LightCoreEngine()` to the `ENGINE_REGISTRY` tuple, import it.

- [ ] **Step 4: Run test to verify it passes** — `pytest tests/test_light_core.py -v` → PASS. If `SectionAbbrevCheck` or `DiagnosisCheck` leak an unexpected code, tighten the check construction (they should not, per ownership map).

- [ ] **Step 5: Commit** — `git add -A && git commit -m "light: LightCoreEngine — только переносимые правила + регистрация"`

---

## Phase 2 — Rulebook structure (deterministic, TDD)

### Task 2.1: Rulebook data + validation

**Files:**
- Create: `protocol_quality/heavy/rulebook.py`
- Test: `tests/test_rulebook.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class RuleEntry: code: str; criterion_id: str; nl: str; judgment: bool`
  - `RULEBOOK: dict[str, tuple[RuleEntry, ...]]` keyed by `criterion_id` (7 keys).
  - `def rulebook_codes() -> frozenset[str]` — every code the rulebook covers.
  - `def validate_rulebook(dictionary: Dictionary, light_owned: frozenset[str]) -> None` — raises `ValueError` if a rulebook code isn't in the dictionary, if a light-owned code (except D18) appears, or if `criterion_id` mismatches the dictionary.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_rulebook.py
from pathlib import Path
from protocol_quality.dictionary import load_dictionary
from protocol_quality.heavy.rulebook import RULEBOOK, rulebook_codes, validate_rulebook, RuleEntry
from protocol_quality.rag.engines import LIGHT_CORE_CODES

DICT = load_dictionary(Path("data/dictionary.json"))

def test_every_entry_code_is_in_dictionary():
    known = {d.code for d in DICT.defects}
    assert rulebook_codes() <= known

def test_rulebook_excludes_light_owned_except_d18():
    overlap = rulebook_codes() & LIGHT_CORE_CODES
    assert overlap == set(), f"rulebook re-covers light-owned codes: {overlap}"

def test_rulebook_criterion_ids_match_dictionary():
    validate_rulebook(DICT, LIGHT_CORE_CODES)  # must not raise

def test_rulebook_covers_all_non_light_codes():
    # Every dictionary code except the light-owned ones must have a rule.
    known = {d.code for d in DICT.defects}
    target = known - LIGHT_CORE_CODES
    missing = target - rulebook_codes()
    assert missing == set(), f"codes with no rule: {sorted(missing)}"
```

- [ ] **Step 2: Run test to verify it fails** — `pytest tests/test_rulebook.py -v` → FAIL (module missing).

- [ ] **Step 3: Implement `rulebook.py`** with the dataclass, `validate_rulebook`, `rulebook_codes`, and an **initial** `RULEBOOK` seeded from the existing `CRITERION_GUIDANCE` + the audit doc, one `RuleEntry` per non-light code across the 7 criteria. Content is refined empirically in Phase 5; this task only needs the structure to validate and cover all codes. Mark `judgment=True` for D02, D07, D10, D12, D13, D17, D19, D40, D44, D47, D49, D59 (irreducible semantic codes).

- [ ] **Step 4: Run test to verify it passes** — `pytest tests/test_rulebook.py -v` → PASS.

- [ ] **Step 5: Commit** — `git add protocol_quality/heavy/rulebook.py tests/test_rulebook.py && git commit -m "heavy: структура рулбука + валидация покрытия словаря"`

---

## Phase 3 — `llm-heavy-rulebook` engine (deterministic, TDD with fake client)

### Task 3.1: Rulebook prompt + confidence schema

**Files:**
- Modify: `protocol_quality/heavy/llm_engine.py` (add `_rulebook_prompt`, extend `_schema` with `уверенность`)
- Test: `tests/test_rulebook_prompt.py`

**Interfaces:**
- Produces: `_rulebook_prompt(criterion_label, section_text, context, entries: Sequence[RuleEntry], criterion_id) -> str` — assembles the closed code list *with its NL criterion per code* and the judgment/«подозрение» note; `_schema_conf(codes) -> dict` adds a required `уверенность` number ∈ [0,1] per нарушение.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_rulebook_prompt.py
from protocol_quality.heavy.llm_engine import _rulebook_prompt, _schema_conf
from protocol_quality.heavy.rulebook import RuleEntry

def test_prompt_lists_code_with_its_nl_rule():
    e = [RuleEntry("D24","medications","у ЧАСТИ препаратов не указана доза (мг/мл/г)",False)]
    p = _rulebook_prompt("Лекарственные средства", "Париет 1 раз в день", {}, e, "medications")
    assert "D24" in p and "не указана доза" in p

def test_schema_requires_confidence():
    s = _schema_conf(["D24"])
    item = s["properties"]["нарушения"]["items"]
    assert "уверенность" in item["properties"] and "уверенность" in item["required"]
```

- [ ] **Step 2: Run to verify fail** — `pytest tests/test_rulebook_prompt.py -v` → FAIL.
- [ ] **Step 3: Implement** `_rulebook_prompt` (each catalogue line becomes `  CODE. <nl criterion>`; judgment entries get a «помечай как подозрение, только при явных основаниях» suffix) and `_schema_conf`.
- [ ] **Step 4: Run to verify pass** — PASS.
- [ ] **Step 5: Commit** — `git commit -am "heavy: сборка промпта из рулбука + поле уверенности"`

### Task 3.2: `LlmHeavyRulebookEngine` + threshold + registry

**Files:**
- Modify: `protocol_quality/heavy/llm_engine.py` (add engine class)
- Modify: `protocol_quality/registry.py` (register)
- Test: `tests/test_rulebook_engine.py`

**Interfaces:**
- Consumes: `RULEBOOK`, `_rulebook_prompt`, `_schema_conf`, existing `_defect`, `_reads_as_no_violation`, presence gate.
- Produces: `@dataclass class LlmHeavyRulebookEngine` — `name="llm-heavy-rulebook"`, `tier="heavy"`, fields `model`, `conf_threshold: float = 0.5`, `judgment_threshold: float = 0.7`. `analyze` / `analyze_with_client(protocol, dictionary, client)`. Drops any нарушение whose `уверенность` < threshold (judgment codes use `judgment_threshold`), conforms to dictionary, dedups by code.

- [ ] **Step 1: Write the failing test (fake client, no Ollama)**

```python
# tests/test_rulebook_engine.py
from pathlib import Path
from protocol_quality.dictionary import load_dictionary
from protocol_quality.contracts import ProtocolDoc
from protocol_quality.heavy.llm_engine import LlmHeavyRulebookEngine

DICT = load_dictionary(Path("data/dictionary.json"))

class FakeClient:
    def __init__(self, by_prompt): self.by_prompt = by_prompt
    def json(self, prompt, schema, **kw):
        for key, payload in self.by_prompt.items():
            if key in prompt: return payload, 1.0
        return {"нарушения": []}, 1.0

def _doc():
    return ProtocolDoc(id="t", title="t", created_at="x", updated_at="x", values={
        "medications": "Париет 1 раз в день", "main_diagnosis": "Гастрит", "icd10": "K29.3", "age": "41"})

def test_high_confidence_defect_kept():
    fake = FakeClient({"Лекарственные средства": {"нарушения": [
        {"код":"D24","цитата":"Париет 1 раз в день","обоснование":"доза не указана","уверенность":0.9}]}})
    eng = LlmHeavyRulebookEngine()
    codes = [d.code for d in eng.analyze_with_client(_doc(), DICT, fake)]
    assert "D24" in codes

def test_low_confidence_dropped():
    fake = FakeClient({"Лекарственные средства": {"нарушения": [
        {"код":"D24","цитата":"","обоснование":"доза не указана","уверенность":0.2}]}})
    codes = [d.code for d in LlmHeavyRulebookEngine().analyze_with_client(_doc(), DICT, fake)]
    assert "D24" not in codes

def test_unknown_code_dropped():
    fake = FakeClient({"Лекарственные средства": {"нарушения": [
        {"код":"D999","цитата":"x","обоснование":"y","уверенность":0.9}]}})
    assert LlmHeavyRulebookEngine().analyze_with_client(_doc(), DICT, fake) == []
```

- [ ] **Step 2: Run to verify fail** — FAIL.
- [ ] **Step 3: Implement** the engine (mirror `LlmHeavyEngine.analyze_with_client`, but build the prompt/schema from `RULEBOOK[criterion.id]`, apply the confidence thresholds, keep `_reads_as_no_violation` and dictionary conformance). Register `LlmHeavyRulebookEngine()` in `ENGINE_REGISTRY`.
- [ ] **Step 4: Run to verify pass** — PASS.
- [ ] **Step 5: Commit** — `git add -A && git commit -m "heavy: LlmHeavyRulebookEngine + порог уверенности + регистрация"`

---

## Phase 4 — Old-vs-new comparison run (deterministic wiring)

### Task 4: Extend `eval_compare.py` for pair comparison + report

**Files:**
- Modify: `scripts/eval_compare.py` (add `--baseline`/`--candidate` pair mode + per-defect FP/FN delta)

**Interfaces:**
- Produces: `compare(old_pair, new_pair, file, split, limit) -> None` printing side-by-side P/R/F1/status/MAE and, per defect code, `tp/fp/fn` delta old→new.

- [ ] **Step 1** Add a `--candidate-light`/`--candidate-heavy` mode that runs both pairs on the same protocols and prints deltas. No new metric math — reuse `eval_pair`.
- [ ] **Step 2** Smoke-run candidate light-only (no LLM) on augmented train to confirm wiring:
  `.venv/bin/python scripts/eval_compare.py --file data/dataset/dataset_augmented_v2.xlsx --split train --light light-core` → prints metrics (recall will be low until Phase 5; that's expected — light-core alone is a floor).
- [ ] **Step 3: Commit** — `git commit -am "eval: режим сравнения пар old→new с дельтой по дефектам"`

---

## Phase 5 — Rulebook authoring (empirical loop — this is where the quality is won)

This phase produces the **content** of `RULEBOOK` (the NL criteria). It is measured, not guessed, so it is a procedure with acceptance gates, not pre-written prose. Run it as a Workflow: fan out per criterion, verify each criterion's rules against held-out augmented-train examples adversarially, then integrate and re-measure the whole pair.

### Task 5.0: Wire the rulebook exclusion

- [ ] Set the heavy engine's `exclude_codes = LIGHT_CORE_CODES` (so the LLM never re-emits presence/abbrev/D03/D06); **do not** exclude D18 (shared: age→light, adult→LLM; dedup by code merges).

### Task 5.1: Per-criterion authoring loop (Workflow)

For each of the 7 criteria, in parallel:
- [ ] Pull the criterion's dictionary defects (minus light-owned) and, from `dataset_augmented_v2.xlsx` train, up to ~15 labeled positive examples and ~15 negatives per code.
- [ ] Draft the NL criterion for each code: an operational, phrasing-independent decision rule (what fact in the text makes it true), quantifier explicit («часть»/«ни у одного»/«все»), judgment codes flagged `[СУЖДЕНИЕ]` + «подозрение».
- [ ] **Adversarial verify:** a second agent checks each drafted rule against the held-out examples — does it fire on the positives without firing on the negatives? Rules that over-fire get tightened or demoted to judgment+threshold.
- [ ] Write the surviving entries into `RULEBOOK[criterion]`.

### Task 5.2: Measure the whole pair and iterate to the gate

- [ ] Run `scripts/eval_compare.py` for `light-core + llm-heavy-rulebook` vs `light-plus + llm-heavy-plus` on **augmented train** (use `--limit` for iteration; full 785 ≈ hours via local LLM — run the full pass once per accepted iteration, `--limit 120` while tuning).
- [ ] Tune per-code confidence thresholds and rule wording where the delta shows regressions.

**Acceptance gate (all three must hold):**
1. **Augmented train:** candidate recall and F1 strictly exceed the `light-plus+llm-heavy-plus` baseline on the same protocols (the generalization win). Report per-defect deltas.
2. **Original train (floor):** candidate F1 ≥ 0.80 (a drop from 0.938 is expected and accepted; a collapse is not). If below, a memorized rule was carrying a code the rulebook now under-detects — fix wording, don't re-hardcode.
3. **Reference (9 real):** manual side-by-side shows the rulebook firing sensibly on ≥ the cases where `light-plus` went silent, without gross false accusations. Qualitative, documented in `docs/rag_reference_probe.md`.

- [ ] Commit the finalized rulebook + measurement notes: `git commit -am "heavy: рулбук — финальные NL-критерии + замеры на аугменте/reference"`

---

## Phase 6 — Integration

### Task 6: Flip the product toggle (only if the gate passed)

**Files:**
- Modify: `webapp/app.py:292` `_REAL_ENGINE = {"light": "light-core", "heavy": "llm-heavy-rulebook"}`
- Modify: `README.md` / `docs/` — document the new engines and the augmented-train result.

- [ ] **Step 1** Change `_REAL_ENGINE` to the new pair. Baselines stay registered for A/B.
- [ ] **Step 2** Run the webapp smoke path: analyze one reference protocol via the "real" toggle, confirm the report renders statuses + defects + score with citations (use the `verify` skill / existing webapp test).
- [ ] **Step 3** Update README engine table + add the augmented-train comparison numbers.
- [ ] **Step 4: Commit** — `git commit -am "integration: продуктовый тумблер → light-core + llm-heavy-rulebook; доки"`

---

## Self-review coverage map (spec → task)

| spec section | task(s) |
|---|---|
| §1 problem / augmented evidence | Task 0 (freezes it as the baseline) |
| §3.1 rulebook artifact | Task 2.1 (structure), Task 5.1 (content) |
| §3.2 heavy engine | Task 3.1, 3.2 |
| §3.3 light-core (decision ①) | Task 1.1, 1.2 |
| §3.4 ownership / dedup / exclude | ownership map, Task 5.0 |
| §4 error handling | reused from `run_tier`/`_salvage_truncated` (Task 3.2 inherits) |
| §5 testing | Tasks 1.1, 1.2, 2.1, 3.1, 3.2 (unit); Task 5.2 (integration) |
| §6 eval triad (decision ②) | Task 0, Task 4, Task 5.2 |
| §7 naming/rollout | Task 1.2, 3.2 (register), Task 6 (toggle) |
| §8 risks (over-fire/qwen) | Task 3.2 thresholds, Task 5.1 adversarial verify |
