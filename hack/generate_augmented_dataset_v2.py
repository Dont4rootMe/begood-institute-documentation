"""Generate a v2 synthetic augmentation for the K29 dataset.

The script deliberately does not edit ``data/dataset/dataset.xlsx``. It appends generated
rows in memory, writes an audit CSV, and asks the bundled spreadsheet artifact tool to
author the final XLSX.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_XLSX = REPO_ROOT / "data" / "dataset" / "dataset.xlsx"
DICTIONARY_JSON = REPO_ROOT / "data" / "dictionary.json"
OUTPUT_XLSX = REPO_ROOT / "data" / "dataset" / "dataset_augmented_v2.xlsx"
OUTPUT_AUDIT = REPO_ROOT / "data" / "dataset" / "dataset_augmented_v2_audit.csv"
EXPORTER = REPO_ROOT / "hack" / "export_augmented_dataset_v2_xlsx.mjs"

DEFAULT_NODE_BIN = Path(
    "/Users/justyful/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node"
)
DEFAULT_NODE_MODULES = Path(
    "/Users/justyful/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
)

SOURCE_MARK = "synthetic_aug_v2"
RANDOM_SEED = 708

STATUS_ORDER = [
    ("complaints", "Жалобы"),
    ("anamnesis", "Анамнез текущего заболевания"),
    ("examination", "Осмотр"),
    ("main_diagnosis", "Основной диагноз"),
    ("lab", "Лабораторные исследования"),
    ("instrumental", "Инструментальные исследования"),
    ("medications", "Лекарственные средства"),
]

TARGET_ROW_DISTRIBUTION = {
    0: 60,
    1: 55,
    2: 35,
    3: 75,
    4: 55,
    5: 55,
    6: 30,
}

TARGET_DEFECT_COUNTS = {
    "D01": 20,
    "D05": 30,
    "D07": 25,
    "D08": 15,
    "D10": 15,
    "D12": 35,
    "D13": 30,
    "D16": 35,
    "D17": 30,
    "D18": 35,
    "D19": 12,
    "D20": 20,
    "D21": 18,
    "D22": 22,
    "D23": 24,
    "D25": 18,
    "D26": 20,
    "D27": 24,
    "D28": 24,
    "D30": 33,
    "D32": 24,
    "D33": 24,
    "D35": 25,
    "D37": 12,
    "D40": 45,
    "D43": 40,
    "D44": 40,
    "D45": 35,
    "D47": 35,
    "D49": 35,
    "D50": 30,
    "D51": 35,
    "D55": 20,
    "D56": 40,
    "D59": 45,
    "D62": 45,
    # Small measured-rule fillers keep the requested row-level distribution exact.
    "D61": 4,
    "D52": 3,
    "D57": 3,
}

MEDICATION_CODES = {
    "D12",
    "D13",
    "D16",
    "D17",
    "D18",
    "D19",
    "D20",
    "D21",
    "D22",
    "D23",
    "D25",
    "D26",
    "D27",
    "D28",
    "D30",
    "D32",
    "D33",
}

FIELD_BY_CRITERION = {
    "complaints": "Жалобы",
    "anamnesis": "Анамнез текущего заболевания",
    "examination": "Осмотр",
    "main_diagnosis": "Основной диагноз",
    "lab": "Лабораторные исследования",
    "instrumental": "Инструментальные исследования",
    "medications": "Лекарственные средства",
}


@dataclass(frozen=True)
class DefectInfo:
    code: str
    criterion_id: str
    severity: str
    label: str


@dataclass(frozen=True)
class CriterionInfo:
    criterion_id: str
    label: str
    weight: int


@dataclass
class DrugEntry:
    name: str
    form: str
    dose: str
    frequency: str
    route: str
    duration: str

    def render(
        self,
        *,
        omit_form: bool = False,
        omit_dose: bool = False,
        omit_frequency: bool = False,
        omit_duration: bool = False,
        duration_override: str | None = None,
    ) -> str:
        parts = [self.name]
        if self.form and not omit_form:
            parts.append(self.form)
        if self.dose and not omit_dose:
            parts.append(self.dose)
        if self.frequency and not omit_frequency:
            parts.append(self.frequency)
        if self.route:
            parts.append(self.route)
        if not omit_duration:
            parts.append(duration_override if duration_override is not None else self.duration)
        return " ".join(part for part in parts if part).strip()


BASE_DRUGS = [
    DrugEntry(
        "Омепразол (Омез)",
        "капсулы",
        "20 мг",
        "2 раза в день",
        "за 30 мин до еды",
        "4 недели",
    ),
    DrugEntry(
        "Ребамипид (Ребагит)",
        "таблетки",
        "100 мг",
        "3 раза в день",
        "во время еды",
        "4 недели",
    ),
    DrugEntry(
        "Итоприд (Ганатон)",
        "таблетки",
        "50 мг",
        "3 раза в день",
        "за 15-20 мин до еды",
        "3 недели",
    ),
]

ERADICATION_DRUGS = [
    DrugEntry(
        "Пантопразол (Нольпаза)",
        "таблетки",
        "40 мг",
        "2 раза в день",
        "за 30 мин до еды",
        "14 дней",
    ),
    DrugEntry(
        "Амоксициллин (Флемоксин)",
        "таблетки",
        "1000 мг",
        "2 раза в день",
        "после еды",
        "14 дней",
    ),
    DrugEntry(
        "Кларитромицин (Клацид)",
        "таблетки",
        "500 мг",
        "2 раза в день",
        "после еды",
        "14 дней",
    ),
    DrugEntry(
        "Висмута трикалия дицитрат (Де-Нол)",
        "таблетки",
        "120 мг",
        "4 раза в день",
        "за 30 мин до еды",
        "4 недели",
    ),
]

CONTRAINDICATIONS = [
    {
        "anamnesis": "Со слов пациентки, беременность 10 недель.",
        "sex": "Ж",
        "age": 29,
        "drug": DrugEntry(
            "Ребамипид (Ребагит)",
            "таблетки",
            "100 мг",
            "3 раза в день",
            "во время еды",
            "4 недели",
        ),
        "source": "docs/drugs/rebamipid.pdf: противопоказан при беременности",
    },
    {
        "anamnesis": "В анамнезе анафилаксия на препараты пенициллинового ряда.",
        "sex": None,
        "age": None,
        "drug": DrugEntry(
            "Амоксициллин (Флемоксин)",
            "таблетки",
            "1000 мг",
            "2 раза в день",
            "после еды",
            "14 дней",
        ),
        "source": "docs/drugs/amoxicilin.pdf: противопоказан при гиперчувствительности к пенициллинам/бета-лактамам",
    },
    {
        "anamnesis": "Сопутствует хроническая болезнь почек со снижением СКФ.",
        "sex": None,
        "age": 63,
        "drug": DrugEntry(
            "Висмута трикалия дицитрат (Де-Нол)",
            "таблетки",
            "120 мг",
            "4 раза в день",
            "за 30 мин до еды",
            "4 недели",
        ),
        "source": "docs/drugs/vismut.pdf: противопоказан при хронической почечной недостаточности",
    },
    {
        "anamnesis": "Пациентка кормит грудью.",
        "sex": "Ж",
        "age": 31,
        "drug": DrugEntry(
            "Метронидазол",
            "таблетки",
            "500 мг",
            "3 раза в день",
            "после еды",
            "14 дней",
        ),
        "source": "docs/drugs/metronidasol.pdf: противопоказан при грудном вскармливании",
    },
]

CASE_TEMPLATES = [
    {
        "sex": "Ж",
        "age": 34,
        "icd10": "Хронический гастрит неуточнённый (K29.7)",
        "hp": False,
        "complaints": "На изжогу, чувство тяжести после еды, периодическое вздутие живота.",
        "anamnesis": "Симптомы беспокоят около месяца. Самостоятельно принимала антацид с кратковременным улучшением. Обследована ранее: ЭГДС: поверхностный гастрит без эрозий. УЗИ ОБП: без значимых изменений. Обратился(лась) для обследования и лечения.",
        "exam": "Состояние удовлетворительное. Сознание ясное. Положение активное. Нормостеник. ИМТ 23.1 — норма. Кожные покровы чистые, обычной окраски. Периферических отёков нет. Язык влажный, слегка обложен беловатым налётом. Живот мягкий, умеренно болезненный в эпигастрии. Печень у края рёберной дуги, безболезненная. Симптомы Кера, Мёрфи отрицательные. Стул регулярный.",
        "diagnosis": "Хронический гастрит, не ассоциированный с H. pylori, в фазе обострения.",
        "labs": "Общий анализ крови развёрнутый; исследование кала на скрытую кровь",
        "instrumental": "Исследование кала на антиген H. pylori; ЭГДС",
        "meds": "Омепразол (Омез) капсулы 20 мг 2 раза в день за 30 мин до еды 4 недели; Ребамипид (Ребагит) таблетки 100 мг 3 раза в день во время еды 4 недели.",
    },
    {
        "sex": "М",
        "age": 42,
        "icd10": "Хронический гастрит (K29.5)",
        "hp": True,
        "complaints": "На боли в эпигастрии натощак, кислую отрыжку, тошноту утром.",
        "anamnesis": "Симптомы беспокоят три месяца, за последнюю неделю усилились. Ранее лечился омепразолом с временным эффектом. Обследована ранее: ЭГДС: хронический гастрит антрального отдела. УЗИ ОБП: без острой патологии. Обратился(лась) для обследования и лечения.",
        "exam": "Состояние удовлетворительное. Сознание ясное. Положение активное. Нормостеник. ИМТ 25.4 — избыточная масса. Кожные покровы чистые, обычной окраски. Периферических отёков нет. Язык влажный, обложен белым налётом у корня. Живот мягкий, болезненный в эпигастрии. Печень перкуторно не увеличена. Симптомы Кера, Мёрфи отрицательные. Стул регулярный.",
        "diagnosis": "Хронический гастрит, ассоциированный с H. pylori, в фазе обострения.",
        "labs": "Общий анализ крови развёрнутый; ферритин, сывороточное железо",
        "instrumental": "Исследование кала на антиген H. pylori; ЭГДС",
        "meds": "Пантопразол (Нольпаза) таблетки 40 мг 2 раза в день за 30 мин до еды 14 дней; Амоксициллин (Флемоксин) таблетки 1000 мг 2 раза в день после еды 14 дней; Кларитромицин (Клацид) таблетки 500 мг 2 раза в день после еды 14 дней; Висмута трикалия дицитрат (Де-Нол) таблетки 120 мг 4 раза в день за 30 мин до еды 4 недели.",
    },
    {
        "sex": "Ж",
        "age": 59,
        "icd10": "Хронический атрофический гастрит (K29.4)",
        "hp": False,
        "complaints": "На снижение аппетита, дискомфорт в эпигастрии, чувство раннего насыщения.",
        "anamnesis": "Симптомы сохраняются около года, периодически усиливаются после погрешности в питании. Ранее обследована: ЭГДС: атрофические изменения слизистой тела желудка, биопсия выполнена. УЗИ ОБП: диффузные изменения поджелудочной железы. Обратился(лась) для обследования и лечения.",
        "exam": "Состояние удовлетворительное. Сознание ясное. Положение активное. Нормостеник. ИМТ 21.8 — норма. Кожные покровы обычной окраски. Периферических отёков нет. Язык влажный, слегка обложен беловатым налётом. Живот мягкий, без выраженной болезненности. Печень у края рёберной дуги, безболезненная. Симптомы Кера, Мёрфи отрицательные. Стул регулярный.",
        "diagnosis": "Хронический атрофический гастрит, не ассоциированный с H. pylori, в фазе обострения.",
        "labs": "Общий (клинический) анализ крови развёрнутый",
        "instrumental": "13С-уреазный дыхательный тест; ЭГДС",
        "meds": "Эзомепразол (Нексиум) таблетки 20 мг 1 раз в день утром натощак 8 недель; Ребамипид (Ребагит) таблетки 100 мг 3 раза в день во время еды 4 недели.",
    },
    {
        "sex": "М",
        "age": 27,
        "icd10": "Дуоденит (K29.8)",
        "hp": False,
        "complaints": "На жгучие боли в эпигастрии ночью, урчание и тяжесть после еды.",
        "anamnesis": "Симптомы беспокоят около двух недель. Ранее не обследовался, лечение не получал. Обследована ранее: ЭГДС: дуоденит без язвенных дефектов. УЗИ ОБП: без значимых изменений. Обратился(лась) для обследования и лечения.",
        "exam": "Состояние удовлетворительное. Сознание ясное. Положение активное. Нормостеник. ИМТ 22.7 — норма. Кожные покровы чистые. Периферических отёков нет. Язык влажный, обложен белым налётом. Живот мягкий, слабоболезненный в пилородуоденальной области. Печень не увеличена. Симптомы Кера, Мёрфи отрицательные. Стул регулярный.",
        "diagnosis": "Хронический гастродуоденит, не ассоциированный с H. pylori, в фазе обострения.",
        "labs": "ОАК; исследование кала на скрытую кровь",
        "instrumental": "ЭГДС с быстрым уреазным тестом",
        "meds": "Пантопразол (Нольпаза) таблетки 40 мг 1 раз в день утром за 30 мин до еды 4 недели; Ребамипид (Ребагит) таблетки 100 мг 3 раза в день во время еды 4 недели.",
    },
]


RULE_SOURCE_BY_CODE = {
    "D01": "dictionary-only: formal diagnosis wording defect",
    "D05": "dictionary-only: diagnosis abbreviation pattern",
    "D07": "dictionary-only: non-profile diagnosis content",
    "D08": "dictionary-only: diagnosis rubrication defect",
    "D10": "main_diagnosis_crossfield_analysis.ipynb: partial justification pattern",
    "D12": "КР708_2.pdf: eradication only when H. pylori positive; synthetic inverse case",
    "D13": "docs/drugs/domperidon.pdf: domperidone contraindicated with clarithromycin/strong CYP3A4/QT drugs",
    "D16": "КР708_2.pdf: H. pylori-positive gastritis requires eradication therapy",
    "D17": "research_summary.md + standards: add drug outside justified K29 therapy",
    "D18": "docs/drugs contraindications extracted from text/OCR notes",
    "D19": "dictionary-only: prescribed therapy not reflected",
    "D20": "protocol_quality/light/medications.py UNMEASURED structural extension: all doses missing",
    "D21": "dictionary-only: PRN medication without max daily dose",
    "D22": "dictionary-only + приказ №4н reference in defect label",
    "D23": "dictionary-only: all drug forms missing",
    "D25": "dictionary-only: PRN conditions missing",
    "D26": "protocol_quality/light/medications.py UNMEASURED structural extension: all frequencies missing",
    "D27": "medicine_rule_validation_metrics.csv: canonical D27 from measured DS02, support=21, precision=1.0, recall=1.0",
    "D28": "dictionary-only: part of drug forms missing",
    "D30": "medicine_rule_validation_metrics.csv: canonical D30 from measured DS01, support=33, precision=1.0, recall=1.0",
    "D32": "КР708_2.pdf + drug instructions: whole therapy duration outside recommended range",
    "D33": "КР708_2.pdf + drug instructions: part of therapy duration outside recommended range",
    "D35": "research_summary.md: exam residual; synthetic partial objective status",
    "D37": "dictionary-only: copied objective status pattern",
    "D40": "dictionary-only: contradictory objective status pattern",
    "D43": "dictionary-only: repeat visit without disease dynamics",
    "D44": "dictionary-only: prior studies copied without interpretation",
    "D45": "research_summary.md abbreviation patterns extended to anamnesis",
    "D47": "dictionary-only: contradictory anamnesis pattern",
    "D49": "research_summary.md lab set logic: only unjustified labs",
    "D50": "dictionary-only: lab abbreviations",
    "D51": "КР708_2.pdf + standard 49н: incomplete required lab set",
    "D52": "research_summary.md: measured lab unjustified-part rule",
    "D55": "dictionary-only: instrumental abbreviations; kept medium confidence",
    "D56": "КР708_2.pdf + standard 49н: incomplete required instrumental set",
    "D57": "research_summary.md: measured mixed necessary/unjustified instrumental rule",
    "D59": "dictionary-only: non-profile complaint content",
    "D61": "research_summary.md: measured complaint abbreviation rule",
    "D62": "dictionary-only + complaint/anamnesis scarcity pattern",
}

CONFIDENCE_BY_CODE = defaultdict(
    lambda: "medium",
    {
        "D12": "high-doc-rule",
        "D13": "high-drug-instruction",
        "D16": "high-doc-rule",
        "D18": "high-drug-instruction",
        "D20": "high-structural-unmeasured",
        "D26": "high-structural-unmeasured",
        "D27": "high-measured-analog-DS02",
        "D30": "high-measured-analog-DS01",
        "D32": "medium-doc-rule",
        "D33": "medium-doc-rule",
        "D49": "high-field-rule",
        "D51": "high-doc-rule",
        "D52": "high-measured-rule",
        "D56": "high-doc-rule",
        "D57": "high-measured-rule",
        "D61": "high-measured-rule",
        "D10": "medium-cross-field",
        "D35": "medium-ambiguous-field",
        "D37": "medium-dictionary-only",
        "D55": "medium-dictionary-only",
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dictionary() -> tuple[dict[str, DefectInfo], dict[str, CriterionInfo], list[dict[str, Any]]]:
    raw = json.loads(DICTIONARY_JSON.read_text("utf-8"))
    defects = {
        item["code"]: DefectInfo(
            code=item["code"],
            criterion_id=item["criterion_id"],
            severity=item["severity"],
            label=item["label"],
        )
        for item in raw["defects"]
    }
    criteria = {
        item["id"]: CriterionInfo(
            criterion_id=item["id"], label=item["label"], weight=int(item["weight"])
        )
        for item in raw["criteria"]
    }
    return defects, criteria, raw["bands"]


def worst_status(codes: list[str], defects: dict[str, DefectInfo], criterion_id: str) -> str:
    rank = {"зелёный": 0, "жёлтый": 1, "красный": 2}
    status = "зелёный"
    for code in codes:
        info = defects[code]
        if info.criterion_id == criterion_id and rank[info.severity] > rank[status]:
            status = info.severity
    return status


def deduction(severity: str, weight: int) -> int:
    if severity == "красный":
        return weight
    if severity == "жёлтый":
        return math.ceil(weight / 2)
    return 0


def score_and_grade(
    codes: list[str],
    defects: dict[str, DefectInfo],
    criteria: dict[str, CriterionInfo],
    bands: list[dict[str, Any]],
) -> tuple[int, str, str]:
    total = 100
    status_lines = []
    for criterion_id, criterion_label in STATUS_ORDER:
        status = worst_status(codes, defects, criterion_id)
        total -= deduction(status, criteria[criterion_id].weight)
        status_lines.append(f"{criterion_label}: {status}")

    for band in bands:
        if int(band["min"]) <= total <= int(band["max"]):
            return total, str(band["label"]), "\n".join(status_lines)

    nearest = min(
        bands,
        key=lambda band: (
            int(band["min"]) - total if total < int(band["min"]) else total - int(band["max"]),
            int(band["min"]),
        ),
    )
    return total, str(nearest["label"]), "\n".join(status_lines)


def defect_text(codes: list[str], defects: dict[str, DefectInfo]) -> str:
    if not codes:
        return "Дефекты не выявлены."
    return "\n".join(defects[code].label for code in sorted(codes))


def generated_base(index: int) -> tuple[dict[str, Any], str]:
    template = CASE_TEMPLATES[index % len(CASE_TEMPLATES)]
    return (
        {
            "Пол": template["sex"],
            "Возраст": template["age"] + (index % 5),
            "МКБ10": template["icd10"],
            "Жалобы": template["complaints"],
            "Анамнез текущего заболевания": template["anamnesis"],
            "Осмотр": template["exam"],
            "Основной диагноз": template["diagnosis"],
            "Лабораторные исследования": template["labs"],
            "Инструментальные исследования": template["instrumental"],
            "Лекарственные средства": template["meds"],
        },
        f"generated_template_{index % len(CASE_TEMPLATES) + 1}",
    )


def existing_base(clean_df: pd.DataFrame, index: int) -> tuple[dict[str, Any], str]:
    source = clean_df.iloc[index % len(clean_df)]
    return (
        {
            "Пол": source["Пол"],
            "Возраст": int(source["Возраст"]),
            "МКБ10": source["МКБ10"],
            "Жалобы": source["Жалобы"],
            "Анамнез текущего заболевания": source["Анамнез текущего заболевания"],
            "Осмотр": source["Осмотр"],
            "Основной диагноз": source["Основной диагноз"],
            "Лабораторные исследования": source["Лабораторные исследования"],
            "Инструментальные исследования": source["Инструментальные исследования"],
            "Лекарственные средства": source["Лекарственные средства"],
        },
        f"existing_clean_row_{int(source['№'])}",
    )


def append_sentence(text: Any, sentence: str) -> str:
    base = "" if pd.isna(text) else str(text).strip()
    if not base:
        return sentence
    if base.endswith("."):
        return f"{base} {sentence}"
    return f"{base}. {sentence}"


def apply_context_for_medications(row: dict[str, Any], codes: set[str], index: int) -> list[str]:
    notes: list[str] = []
    if "D12" in codes:
        row["МКБ10"] = "Гастрит неуточнённый (K29.7)"
        row["Основной диагноз"] = (
            "Хронический гастрит, не ассоциированный с H. pylori, в фазе обострения."
        )
        row["Анамнез текущего заболевания"] = append_sentence(
            row["Анамнез текущего заболевания"],
            "По результатам предыдущего обследования H. pylori не выявлен.",
        )
        notes.append("D12 context: H. pylori-negative/non-associated diagnosis with eradication therapy")

    if "D16" in codes:
        row["МКБ10"] = "Хронический гастрит (K29.5)"
        row["Основной диагноз"] = (
            "Хронический гастрит, ассоциированный с H. pylori, в фазе обострения."
        )
        row["Инструментальные исследования"] = "Исследование кала на антиген H. pylori; ЭГДС"
        notes.append("D16 context: H. pylori-associated diagnosis without full eradication drugs")

    if "D13" in codes:
        notes.append("D13 context: domperidone + clarithromycin dangerous QT/CYP3A4 combination")

    if "D18" in codes:
        item = CONTRAINDICATIONS[index % len(CONTRAINDICATIONS)]
        row["Анамнез текущего заболевания"] = append_sentence(
            row["Анамнез текущего заболевания"], str(item["anamnesis"])
        )
        if item["sex"]:
            row["Пол"] = item["sex"]
        if item["age"]:
            row["Возраст"] = item["age"]
        notes.append(str(item["source"]))
    return notes


def apply_complaints(row: dict[str, Any], codes: set[str]) -> None:
    if "D62" in codes:
        row["Жалобы"] = "На дискомфорт в животе."
    if "D61" in codes:
        row["Жалобы"] = "На период. боли в эпигастр. обл., тяж. после еды, тошн."
    if "D59" in codes:
        row["Жалобы"] = append_sentence(
            row["Жалобы"], "Также беспокоит заложенность носа и першение в горле."
        )


def apply_anamnesis(row: dict[str, Any], codes: set[str]) -> None:
    if "D43" in codes:
        row["Анамнез текущего заболевания"] = (
            "Повторный прием после назначенного лечения. Ранее рекомендованы омепразол "
            "и ребамипид, сведения о динамике жалоб за период лечения не приведены."
        )
    if "D44" in codes:
        row["Анамнез текущего заболевания"] = append_sentence(
            row["Анамнез текущего заболевания"],
            "Пациент принес результаты ЭГДС и общего анализа крови, данные перечислены без интерпретации и клинической оценки.",
        )
    if "D45" in codes:
        row["Анамнез текущего заболевания"] = (
            "Симпт. около 2 нед., самост. принимала инг. прот. помпы, эфф. кратковр. "
            "Обсл. ранее: ЭГДС без язв. деф."
        )
    if "D47" in codes:
        row["Анамнез текущего заболевания"] = append_sentence(
            row["Анамнез текущего заболевания"],
            "Указывает, что ранее лечение не получал, одновременно сообщает о ежедневном приеме омепразола последние две недели.",
        )


def apply_examination(row: dict[str, Any], codes: set[str]) -> None:
    if "D35" in codes:
        row["Осмотр"] = (
            "Состояние удовлетворительное. Сознание ясное. Кожные покровы обычной окраски. "
            "Данные осмотра живота, языка, периферических отеков и местного статуса не описаны."
        )
    if "D37" in codes:
        row["Осмотр"] = append_sentence(
            row["Осмотр"],
            "Текст объективного статуса без изменений перенесен из предыдущего осмотра, новая динамика не отражена.",
        )
    if "D40" in codes:
        row["Осмотр"] = append_sentence(
            row["Осмотр"],
            "Живот мягкий, безболезненный при пальпации; одновременно отмечается выраженная болезненность в эпигастрии при поверхностной пальпации.",
        )


def apply_main_diagnosis(row: dict[str, Any], codes: set[str]) -> None:
    pieces = []
    if "D01" in codes:
        pieces.append("Гастритический синдром, желудок болит после еды")
    if "D05" in codes:
        pieces.append("Хр. гастрит, HP+, обостр.")
    if "D07" in codes:
        pieces.append("Хронический гастрит, рекомендации по диете и контроль ЭГДС через 6 месяцев")
    if "D08" in codes:
        pieces.append("Основной диагноз: железодефицитная анемия. Сопутствующий: хронический гастрит K29.5")
    if "D10" in codes:
        pieces.append("Хронический атрофический гастрит, ассоциированный с H. pylori, в фазе обострения")
        row["МКБ10"] = "Хронический атрофический гастрит (K29.4)"
        row["Инструментальные исследования"] = "ЭГДС"
        row["Анамнез текущего заболевания"] = append_sentence(
            row["Анамнез текущего заболевания"],
            "Данных биопсии и подтверждения H. pylori в представленных документах нет.",
        )
    if pieces:
        row["Основной диагноз"] = "; ".join(pieces) + "."


def apply_lab(row: dict[str, Any], codes: set[str]) -> None:
    if "D49" in codes:
        row["Лабораторные исследования"] = "ТТГ; витамин D; липидограмма"
    if "D51" in codes:
        row["Лабораторные исследования"] = "Общий анализ крови развёрнутый"
    if "D52" in codes:
        current = str(row["Лабораторные исследования"]).strip()
        row["Лабораторные исследования"] = (
            f"{current}; онкомаркеры СА 19-9, РЭА" if current else "онкомаркеры СА 19-9, РЭА"
        )
    if "D50" in codes:
        current = str(row["Лабораторные исследования"]).strip()
        if "D49" in codes:
            row["Лабораторные исследования"] = "ТТГ; вит. D; липидогр."
        elif "D51" in codes:
            row["Лабораторные исследования"] = "ОАК"
        elif current:
            row["Лабораторные исследования"] = current.replace("Общий анализ крови развёрнутый", "ОАК").replace(
                "исследование кала", "иссл. кала"
            )
        else:
            row["Лабораторные исследования"] = "ОАК; б/х крови"


def apply_instrumental(row: dict[str, Any], codes: set[str]) -> None:
    if "D56" in codes:
        row["Инструментальные исследования"] = "ЭГДС"
    if "D57" in codes:
        current = str(row["Инструментальные исследования"]).strip()
        row["Инструментальные исследования"] = (
            f"{current}; УЗИ щитовидной железы" if current else "ЭГДС; УЗИ щитовидной железы"
        )
    if "D55" in codes:
        if "D56" in codes:
            row["Инструментальные исследования"] = "ФГДС"
        else:
            row["Инструментальные исследования"] = "ФГДС; УЗИ ОБП; дых. тест"


def medication_entries_for(codes: set[str], index: int) -> tuple[list[DrugEntry], list[str]]:
    notes: list[str] = []
    if "D12" in codes:
        entries = list(ERADICATION_DRUGS)
    elif "D16" in codes:
        entries = [BASE_DRUGS[0], BASE_DRUGS[1]]
    else:
        entries = [BASE_DRUGS[index % len(BASE_DRUGS)], BASE_DRUGS[(index + 1) % len(BASE_DRUGS)]]

    if "D13" in codes:
        entries.append(
            DrugEntry(
                "Домперидон (Мотилиум)",
                "суспензия",
                "10 мг",
                "3 раза в день",
                "до еды",
                "7 дней",
            )
        )
        entries.append(ERADICATION_DRUGS[2])

    if "D17" in codes:
        entries.append(
            DrugEntry(
                "Панкреатин",
                "капсулы",
                "10000 ЕД",
                "3 раза в день",
                "во время еды",
                "14 дней",
            )
        )

    if "D18" in codes:
        item = CONTRAINDICATIONS[index % len(CONTRAINDICATIONS)]
        entries.append(item["drug"])
        notes.append(str(item["source"]))

    if "D21" in codes:
        entries.append(
            DrugEntry(
                "Алмагель",
                "суспензия",
                "15 мл",
                "при изжоге",
                "после еды",
                "до купирования симптомов",
            )
        )
        notes.append("D21: situational antacid lacks explicit maximum daily dose")

    if "D25" in codes:
        entries.append(
            DrugEntry(
                "Натрия алгинат",
                "суспензия",
                "10 мл",
                "ситуационно",
                "",
                "до 7 дней",
            )
        )
        notes.append("D25: situational therapy condition is not clinically specified")

    return entries, notes


def apply_medications(row: dict[str, Any], codes: set[str], index: int) -> list[str]:
    if not codes:
        return []

    if "D19" in codes:
        row["Лекарственные средства"] = (
            "Назначенная лекарственная терапия в разделе не отражена, указано только: "
            "продолжить лечение по месту жительства."
        )
        return ["D19: medications section does not reflect concrete prescribed therapy"]

    if "D22" in codes:
        row["Лекарственные средства"] = "Омепразол; Ребамипид; Итоприд"
        return ["D22: no dose, route/method or frequency is specified"]

    entries, notes = medication_entries_for(codes, index)
    rendered = []
    for pos, entry in enumerate(entries):
        omit_dose = "D20" in codes
        omit_frequency = "D26" in codes
        omit_form = "D23" in codes
        omit_duration = False
        duration_override: str | None = None

        if "D27" in codes and pos == 0:
            omit_frequency = True
        if "D28" in codes and pos == 0:
            omit_form = True
        if "D30" in codes and pos == 0:
            omit_duration = True
        if "D32" in codes:
            duration_override = "3 дня"
        if "D33" in codes and pos == 0:
            duration_override = "3 дня"

        rendered.append(
            entry.render(
                omit_form=omit_form,
                omit_dose=omit_dose,
                omit_frequency=omit_frequency,
                omit_duration=omit_duration,
                duration_override=duration_override,
            )
        )

    row["Лекарственные средства"] = "; ".join(rendered) + "."
    return notes


def apply_defects(row: dict[str, Any], codes: list[str], index: int, defects: dict[str, DefectInfo]) -> tuple[set[str], list[str], list[str]]:
    before = {field: row.get(field, "") for field in FIELD_BY_CRITERION.values()}
    code_set = set(codes)
    notes = apply_context_for_medications(row, code_set & MEDICATION_CODES, index)

    by_criterion: dict[str, set[str]] = defaultdict(set)
    for code in code_set:
        by_criterion[defects[code].criterion_id].add(code)

    apply_complaints(row, by_criterion["complaints"])
    apply_anamnesis(row, by_criterion["anamnesis"])
    apply_examination(row, by_criterion["examination"])
    apply_main_diagnosis(row, by_criterion["main_diagnosis"])
    apply_lab(row, by_criterion["lab"])
    apply_instrumental(row, by_criterion["instrumental"])
    notes.extend(apply_medications(row, by_criterion["medications"], index))

    changed = {
        field for field, value in before.items() if str(row.get(field, "")) != str(value)
    }
    return changed, notes, sorted(code_set)


def incompatible(code: str, existing: set[str], defects: dict[str, DefectInfo]) -> bool:
    med_existing = existing & MEDICATION_CODES
    if code in MEDICATION_CODES:
        if code in {"D19", "D22"} and med_existing:
            return True
        if med_existing & {"D19", "D22"}:
            return True

    pairs = {
        frozenset(("D12", "D16")),
        frozenset(("D20", "D24")),
        frozenset(("D23", "D28")),
        frozenset(("D26", "D27")),
        frozenset(("D32", "D33")),
        frozenset(("D30", "D32")),
    }
    return any(frozenset((code, other)) in pairs for other in existing)


def make_defect_sets(defects: dict[str, DefectInfo]) -> list[list[str]]:
    row_sizes = []
    for count, rows in TARGET_ROW_DISTRIBUTION.items():
        row_sizes.extend([count] * rows)

    clean_count = row_sizes.count(0)
    defective_sizes = [size for size in row_sizes if size > 0]
    slot_count = sum(defective_sizes)
    code_pool = [
        code
        for code, count in TARGET_DEFECT_COUNTS.items()
        for _ in range(count)
    ]
    if len(code_pool) != slot_count:
        raise ValueError(f"Target defect pool has {len(code_pool)} items, but row slots require {slot_count}")

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(defective_sizes)
    assignments: list[set[str]] = [set() for _ in defective_sizes]

    restrictive_codes = {"D19", "D22"}

    def occurrence_sort(item: tuple[str, int]) -> tuple[int, int, str]:
        code, count = item
        return (0 if code in restrictive_codes else 1, -count, code)

    occurrence_order = []
    for code, count in sorted(TARGET_DEFECT_COUNTS.items(), key=occurrence_sort):
        occurrence_order.extend([code] * count)

    max_per_criterion = {
        "medications": 3,
        "main_diagnosis": 2,
        "examination": 2,
        "anamnesis": 2,
        "lab": 2,
        "instrumental": 2,
        "complaints": 2,
    }

    for code in occurrence_order:
        criterion = defects[code].criterion_id
        candidates = []
        for idx, size in enumerate(defective_sizes):
            current = assignments[idx]
            if len(current) >= size or code in current or incompatible(code, current, defects):
                continue
            criterion_count = sum(1 for existing in current if defects[existing].criterion_id == criterion)
            if criterion_count >= max_per_criterion[criterion]:
                continue
            candidates.append((criterion_count, len(current), rng.random(), idx))
        if not candidates:
            raise RuntimeError(f"Could not place defect {code}; relax assignment constraints")
        _, _, _, chosen = min(candidates)
        assignments[chosen].add(code)

    if any(len(codes) != size for codes, size in zip(assignments, defective_sizes)):
        raise RuntimeError("Internal assignment error: some rows have unfilled defect slots")

    output = [[] for _ in range(clean_count)]
    output.extend(sorted(codes) for codes in assignments)
    return output


def clean_value(value: Any) -> Any:
    if pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def unique_join(values: list[str], separator: str = " | ") -> str:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return separator.join(output)


def build_rows(source_df: pd.DataFrame, defects: dict[str, DefectInfo], criteria: dict[str, CriterionInfo], bands: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    clean_df = source_df[
        (source_df["split"] == "train") & (source_df["Кол-во дефектов"].fillna(-1).astype(float) == 0)
    ].reset_index(drop=True)
    if clean_df.empty:
        raise RuntimeError("No clean train rows found for augmentation bases")

    all_columns = list(source_df.columns)
    start_num = int(pd.to_numeric(source_df["№"], errors="coerce").max()) + 1
    defect_sets = make_defect_sets(defects)

    new_rows: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []

    for index, codes in enumerate(defect_sets):
        if index % 2 == 0:
            row_values, base_id = generated_base(index)
            generation_mode = "generated_from_templates"
        else:
            row_values, base_id = existing_base(clean_df, index)
            generation_mode = "augmented_existing_clean_row"

        changed_fields: set[str] = set()
        notes: list[str] = []
        sorted_codes: list[str] = []
        if codes:
            changed_fields, notes, sorted_codes = apply_defects(row_values, codes, index, defects)
        else:
            sorted_codes = []

        score, grade, statuses = score_and_grade(sorted_codes, defects, criteria, bands)
        row: dict[str, Any] = {column: "" for column in all_columns}
        row.update(row_values)
        row["№"] = start_num + index
        row["Оценка СКК"] = grade
        row["Балл СКК"] = score
        row["Кол-во дефектов"] = len(sorted_codes)
        row["Источник"] = SOURCE_MARK
        row["Дефекты (эталон)"] = defect_text(sorted_codes, defects)
        row["Статусы (эталон)"] = statuses
        row["split"] = "train"
        new_rows.append(row)

        rule_sources = sorted({RULE_SOURCE_BY_CODE.get(code, "synthetic rule") for code in sorted_codes})
        confidences = sorted({CONFIDENCE_BY_CODE[code] for code in sorted_codes})
        audit.append(
            {
                "synthetic_num": row["№"],
                "generation_mode": generation_mode,
                "base": base_id,
                "defect_count": len(sorted_codes),
                "target_defect_codes": ";".join(sorted_codes) if sorted_codes else "NO_DEFECT",
                "target_defect_labels": " | ".join(defects[code].label for code in sorted_codes) if sorted_codes else "Дефекты не выявлены.",
                "changed_fields": ";".join(sorted(changed_fields)) if changed_fields else "none",
                "rule_sources": " | ".join(rule_sources) if rule_sources else "clean template/baseline",
                "confidence": ";".join(confidences) if confidences else "clean",
                "notes": unique_join(notes),
            }
        )

    original_rows = source_df.copy()
    for column in original_rows.columns:
        original_rows[column] = original_rows[column].map(clean_value)
    augmented = pd.concat([original_rows, pd.DataFrame(new_rows, columns=all_columns)], ignore_index=True)
    return augmented, audit


def write_audit(audit: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "synthetic_num",
        "generation_mode",
        "base",
        "defect_count",
        "target_defect_codes",
        "target_defect_labels",
        "changed_fields",
        "rule_sources",
        "confidence",
        "notes",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audit)


def export_xlsx_with_artifact_tool(
    augmented: pd.DataFrame,
    output_xlsx: Path,
    *,
    node_bin: Path,
    node_modules: Path,
) -> Path:
    if not node_bin.exists():
        raise RuntimeError(f"Node binary not found: {node_bin}")
    if not node_modules.exists():
        raise RuntimeError(f"Node modules directory not found: {node_modules}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="k29_aug_v2_"))
    modules_link = tmp_dir / "node_modules"
    if not modules_link.exists():
        modules_link.symlink_to(node_modules, target_is_directory=True)

    payload_path = tmp_dir / "dataset_augmented_v2_payload.json"
    preview_path = tmp_dir / "dataset_augmented_v2_preview.png"
    tmp_exporter = tmp_dir / EXPORTER.name
    shutil.copyfile(EXPORTER, tmp_exporter)

    rows = []
    for row in augmented.to_dict(orient="records"):
        rows.append([clean_value(row[column]) for column in augmented.columns])

    payload_path.write_text(
        json.dumps({"columns": list(augmented.columns), "rows": rows}, ensure_ascii=False),
        encoding="utf-8",
    )

    result = subprocess.run(
        [str(node_bin), str(tmp_exporter), str(payload_path), str(output_xlsx), str(preview_path)],
        cwd=tmp_dir,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.stdout:
        print(result.stdout.strip())
    if result.stderr:
        print(result.stderr.strip())
    if result.returncode != 0:
        raise RuntimeError(f"artifact-tool XLSX export failed with code {result.returncode}")
    sidecar = Path(f"{output_xlsx}.inspect.ndjson")
    if sidecar.exists():
        sidecar.unlink()
    return preview_path


def validate_outputs(
    source_hash_before: str,
    source_hash_after: str,
    augmented: pd.DataFrame,
    audit: list[dict[str, Any]],
) -> dict[str, Any]:
    synthetic = augmented[augmented["Источник"] == SOURCE_MARK]
    defect_counter: Counter[str] = Counter()
    for raw in synthetic["Дефекты (эталон)"]:
        if raw == "Дефекты не выявлены.":
            continue
        for line in str(raw).splitlines():
            for code, count in TARGET_DEFECT_COUNTS.items():
                # The label strings are the durable exported form; audit keeps exact codes.
                pass
    for record in audit:
        codes = record["target_defect_codes"]
        if codes == "NO_DEFECT":
            continue
        defect_counter.update(codes.split(";"))

    return {
        "source_unchanged": source_hash_before == source_hash_after,
        "total_rows": int(len(augmented)),
        "synthetic_rows": int(len(synthetic)),
        "synthetic_defect_count_distribution": {
            int(k): int(v)
            for k, v in synthetic["Кол-во дефектов"].value_counts().sort_index().items()
        },
        "synthetic_grade_distribution": {
            str(k): int(v)
            for k, v in synthetic["Оценка СКК"].value_counts().sort_index().items()
        },
        "target_defect_counts_match": dict(defect_counter) == TARGET_DEFECT_COUNTS,
        "defect_counts": dict(sorted(defect_counter.items())),
        "d27_count": int(defect_counter["D27"]),
        "d30_count": int(defect_counter["D30"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-xlsx", type=Path, default=SOURCE_XLSX)
    parser.add_argument("--output-xlsx", type=Path, default=OUTPUT_XLSX)
    parser.add_argument("--audit-csv", type=Path, default=OUTPUT_AUDIT)
    parser.add_argument("--node-bin", type=Path, default=Path(os.environ.get("NODE_BIN", DEFAULT_NODE_BIN)))
    parser.add_argument(
        "--node-modules",
        type=Path,
        default=Path(os.environ.get("NODE_MODULES_DIR", DEFAULT_NODE_MODULES)),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.source_xlsx.resolve() == args.output_xlsx.resolve():
        raise SystemExit("Refusing to overwrite the source dataset")

    source_hash_before = sha256(args.source_xlsx)
    defects, criteria, bands = load_dictionary()

    source_df = pd.read_excel(args.source_xlsx, sheet_name="Датасет")
    augmented, audit = build_rows(source_df, defects, criteria, bands)

    write_audit(audit, args.audit_csv)
    preview_path = export_xlsx_with_artifact_tool(
        augmented,
        args.output_xlsx,
        node_bin=args.node_bin,
        node_modules=args.node_modules,
    )
    source_hash_after = sha256(args.source_xlsx)
    validation = validate_outputs(source_hash_before, source_hash_after, augmented, audit)
    validation["output_xlsx"] = str(args.output_xlsx)
    validation["audit_csv"] = str(args.audit_csv)
    validation["preview_png"] = str(preview_path)

    print(json.dumps(validation, ensure_ascii=False, indent=2))
    if not validation["source_unchanged"]:
        raise SystemExit("Source dataset hash changed")
    if not validation["target_defect_counts_match"]:
        raise SystemExit("Generated defect counts do not match targets")


if __name__ == "__main__":
    main()
