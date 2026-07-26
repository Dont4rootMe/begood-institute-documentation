"""Детекция неинформативности через локальную LLM.

Правила на честном бенчмарке разваливаются: анамнез 1.000 на корпусе против **0.426**
здесь, на пограничных примерах recall **0.026**. Причина не в порогах — задача требует
прочитать текст и понять, сказано ли по существу. `anam_061` упоминает все четыре оси
анамнеза («длительность не помнит», «обследовалась, результаты не предоставила»,
«лечение принимала, названия не помнит») и не несёт ни одного факта. По ключевым словам
это 4 из 4, содержательно — 0 из 4.

## Ключевое решение: модель ИЗВЛЕКАЕТ, правило РЕШАЕТ

Модель не спрашивается «есть ли дефект». Она отвечает на фактические вопросы — какие
жалобы названы, какие характеристики указаны, какие оси анамнеза раскрыты, какие органы
описаны, — а вердикт выносит код по явному порогу.

Три причины, и все практические:

* **Проверяемость.** ТЗ §13 требует «человек в контуре»: вывод есть подсказка эксперту.
  «Дефект, потому что описан только язык, а живот и печень не осмотрены» эксперт может
  оспорить. «Дефект, потому что модель так решила» — нет.
* **Настраиваемость.** Порог меняется без переписывания промпта и без повторного прогона
  модели: извлечённая структура кэшируется, политика применяется поверх.
* **Устойчивость.** Извлечь перечень проще, чем вынести оценочное суждение, и на этом
  модели ошибаются реже.

## Модель

`qwen3.5:35b` локально через Ollama. Замер на M1 Max: 1.35 с на запрос в прогретом
состоянии, 8.3 с холодный старт. Это тяжёлый уровень — по расфокусу поля и кнопке
«Проверить», а не на каждое нажатие клавиши.

`think=False` обязателен: модель рассуждающая, и без этого весь бюджет токенов уходит в
размышление, а видимый ответ приходит пустым. `temperature=0` — вывод идёт эксперту, и
один протокол обязан давать один вердикт.

Запуск:  PYTHONPATH=research uv run python research/completeness_llm.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import llm

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "datasets" / "benchmarks" / "completeness"


@dataclass
class Case:
    id: str
    section: str
    text: str
    defect: bool
    subtype: str
    difficulty: str
    note: str = ""


def load_bench(subtypes: Iterable[str] | None = None) -> list[Case]:
    wanted = set(subtypes) if subtypes else None
    cases: list[Case] = []
    for path in sorted(BENCH_DIR.glob("*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if wanted and o["subtype"] not in wanted:
                continue
            cases.append(
                Case(o["id"], o.get("section", ""), o["text"], bool(o["defect"]),
                     o["subtype"], o.get("difficulty", "?"), o.get("note", ""))
            )
    return cases


# --- Схемы извлечения ---------------------------------------------------------
#
# Каждая — JSON Schema для structured output Ollama. Модель обязана вернуть валидный
# JSON этой формы; уговоры в промпте не нужны и не работают так надёжно.

SCHEMA_COMPLAINTS = {
    "type": "object",
    "properties": {
        "жалобы": {"type": "array", "items": {"type": "string"},
                   "description": "разные по существу жалобы, без синонимов"},
        "характеристики": {"type": "array", "items": {"type": "string"},
                           "description": "локализация, характер, время, интенсивность, длительность, провоцирующие факторы"},
    },
    "required": ["жалобы", "характеристики"],
}

SCHEMA_ANAMNESIS = {
    "type": "object",
    "properties": {
        "начало": {"type": "boolean", "description": "указано, КОГДА началось заболевание"},
        "развитие": {"type": "boolean", "description": "описано, КАК протекало, динамика"},
        "обследование": {"type": "boolean", "description": "сказано, чем обследовались, ИЛИ явно что не обследовались"},
        "лечение": {"type": "boolean", "description": "сказано, чем лечились и с каким эффектом, ИЛИ явно что не лечились"},
    },
    "required": ["начало", "развитие", "обследование", "лечение"],
}

SCHEMA_THERAPY = {
    "type": "object",
    "properties": {
        "упомянуто_лечение": {
            "type": "boolean",
            "description": "сказано ли хоть что-то о предшествующем лечении, включая явный отказ или его отсутствие",
        },
        "цитата": {"type": "string", "description": "фрагмент текста, на котором основан вывод; пустая строка если нет"},
    },
    "required": ["упомянуто_лечение", "цитата"],
}

SCHEMA_EXAM = {
    "type": "object",
    "properties": {
        "язык": {"type": "boolean", "description": "описан ли язык СОДЕРЖАТЕЛЬНО, а не просто упомянут"},
        "живот": {"type": "boolean", "description": "описана ли пальпация живота содержательно"},
        "печень": {"type": "boolean", "description": "описана ли печень содержательно"},
        "общее_состояние": {"type": "boolean"},
        "кожные_покровы": {"type": "boolean"},
    },
    "required": ["язык", "живот", "печень", "общее_состояние", "кожные_покровы"],
}

_RULE = (
    "Ты — врач-эксперт по качеству медицинской документации. Отвечай ТОЛЬКО фактами из "
    "текста. Не додумывай то, чего в нём нет, и не оценивай качество — оценку сделают "
    "без тебя."
)

PROMPTS: dict[str, tuple[str, dict[str, Any]]] = {
    "complaints_detail": (
        "Перечисли жалобы пациента и их характеристики.\n\n"
        "ЖАЛОБЫ — разные по существу ощущения. «Боль и жжение» в одном месте — ОДНА "
        "жалоба, названная двумя словами. «Боль и тяжесть» — ДВЕ разные.\n"
        "ХАРАКТЕРИСТИКИ — локализация, характер, время появления, интенсивность (в том "
        "числе по шкале ВАШ), длительность, провоцирующие и облегчающие факторы.\n\n"
        "Раздел «Жалобы»:\n{text}",
        SCHEMA_COMPLAINTS,
    ),
    "anamnesis_completeness": (
        "Определи, какие сведения РАСКРЫТЫ в анамнезе. Ось считается раскрытой, только "
        "если несёт конкретный факт.\n\n"
        "ВАЖНО: «длительность не помнит», «обследовалась, результаты не предоставила», "
        "«лечение принимала, названия не помнит» — это НЕ раскрытые оси. Слово есть, "
        "факта нет.\n"
        "А вот явное отрицание — «не обследовался», «лечения не получал», «от ЭГДС "
        "отказалась» — ось ЗАКРЫВАЕТ: врач спросил и зафиксировал ответ.\n"
        "План на будущее — «планируется ЭГДС», «направлен на обследование» — ось НЕ "
        "закрывает.\n\n"
        "Раздел «Анамнез текущего заболевания»:\n{text}",
        SCHEMA_ANAMNESIS,
    ),
    "anamnesis_therapy": (
        "Сказано ли в тексте что-либо о ПРЕДШЕСТВУЮЩЕМ лечении заболевания?\n\n"
        "Засчитывается ЛЮБОЕ упоминание, включая отрицательное: назначенная врачом "
        "терапия, самостоятельный приём, отказ от лечения, «лечение не получал», "
        "«препаратов не принимает».\n"
        "НЕ засчитывается: лечение ДРУГИХ заболеваний, не связанных с текущим; планы на "
        "будущее лечение.\n\n"
        "Раздел «Анамнез текущего заболевания»:\n{text}",
        SCHEMA_THERAPY,
    ),
    "exam_systems": (
        "Определи, какие органы и системы описаны в осмотре СОДЕРЖАТЕЛЬНО.\n\n"
        "Содержательно — значит сказано, ЧТО именно обнаружено: «язык обложен белым "
        "налётом», «живот мягкий, безболезненный», «печень у края рёберной дуги».\n"
        "Формальное упоминание без результата — «живот осмотрен», «печень пальпируется» "
        "без описания — НЕ считается описанным.\n\n"
        "Раздел «Осмотр»:\n{text}",
        SCHEMA_EXAM,
    ),
}


# --- Политика: структура -> вердикт -------------------------------------------
#
# Пороги здесь, а не в промпте. Меняются без повторного прогона модели.

def verdict_complaints(x: dict[str, Any]) -> tuple[bool, str]:
    n_c = len(x.get("жалобы") or [])
    n_f = len(x.get("характеристики") or [])
    if n_c >= 2:
        return False, f"названо жалоб: {n_c}"
    if n_c == 1 and n_f >= 3:
        return False, f"одна жалоба, но характеристик: {n_f}"
    return True, f"жалоб {n_c}, характеристик {n_f} — детализация недостаточна"


def verdict_anamnesis(x: dict[str, Any]) -> tuple[bool, str]:
    axes = {"начало": "когда началось", "развитие": "динамика",
            "обследование": "обследование", "лечение": "лечение"}
    missing = [label for key, label in axes.items() if not x.get(key)]
    if len(missing) >= 2:
        return True, "не раскрыто: " + ", ".join(missing)
    return False, f"раскрыто осей: {4 - len(missing)} из 4"


def verdict_therapy(x: dict[str, Any]) -> tuple[bool, str]:
    if x.get("упомянуто_лечение"):
        quote = (x.get("цитата") or "").strip()
        return False, f"лечение отражено: «{quote[:60]}»" if quote else "лечение отражено"
    return True, "о предшествующем лечении не сказано ничего"


def verdict_exam(x: dict[str, Any]) -> tuple[bool, str]:
    profile = {"язык": "язык", "живот": "живот", "печень": "печень"}
    missing = [label for key, label in profile.items() if not x.get(key)]
    if missing:
        return True, "не описаны профильные органы: " + ", ".join(missing)
    return False, "профильные органы описаны"


VERDICTS: dict[str, Callable[[dict[str, Any]], tuple[bool, str]]] = {
    "complaints_detail": verdict_complaints,
    "anamnesis_completeness": verdict_anamnesis,
    "anamnesis_therapy": verdict_therapy,
    "exam_systems": verdict_exam,
}


@dataclass
class Score:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    errors: int = 0
    ms: list[float] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / total if total else 0.0


def run(cases: list[Case], client: llm.Client, *, verbose: bool = False):
    by_subtype: dict[str, Score] = {}
    by_difficulty: dict[str, Score] = {}
    mistakes: list[tuple[Case, bool, str]] = []

    for i, case in enumerate(cases, 1):
        prompt_tpl, schema = PROMPTS[case.subtype]
        score = by_subtype.setdefault(case.subtype, Score())
        diff = by_difficulty.setdefault(case.difficulty, Score())
        try:
            extracted, ms = client.json(
                prompt_tpl.format(text=case.text), schema, system=_RULE, max_tokens=500
            )
            predicted, reason = VERDICTS[case.subtype](extracted)
        except Exception as error:  # noqa: BLE001 — сеть/парсинг, обе восстановимы
            score.errors += 1
            if verbose:
                print(f"  [{case.id}] ОШИБКА: {type(error).__name__}: {error}", flush=True)
            continue

        score.ms.append(ms)
        for bucket in (score, diff):
            if predicted and case.defect:
                bucket.tp += 1
            elif predicted and not case.defect:
                bucket.fp += 1
            elif not predicted and case.defect:
                bucket.fn += 1
            else:
                bucket.tn += 1
        if predicted != case.defect:
            mistakes.append((case, predicted, reason))
        if verbose and i % 25 == 0:
            print(f"  ...{i}/{len(cases)}", flush=True)

    return by_subtype, by_difficulty, mistakes


def table(title: str, scores: dict[str, Score]) -> None:
    print(f"\n{title}")
    header = f"{'':30} {'n':>4} {'P':>6} {'R':>6} {'F1':>6} {'acc':>6} {'TP':>4} {'FP':>4} {'FN':>4} {'err':>4}"
    print(header)
    print("-" * len(header))
    total = Score()
    for name, s in scores.items():
        n = s.tp + s.fp + s.fn + s.tn
        print(f"{name:30} {n:4} {s.precision:6.3f} {s.recall:6.3f} {s.f1:6.3f} "
              f"{s.accuracy:6.3f} {s.tp:4} {s.fp:4} {s.fn:4} {s.errors:4}")
        for attr in ("tp", "fp", "fn", "tn", "errors"):
            setattr(total, attr, getattr(total, attr) + getattr(s, attr))
        total.ms.extend(s.ms)
    n = total.tp + total.fp + total.fn + total.tn
    print("-" * len(header))
    print(f"{'МИКРО':30} {n:4} {total.precision:6.3f} {total.recall:6.3f} {total.f1:6.3f} "
          f"{total.accuracy:6.3f} {total.tp:4} {total.fp:4} {total.fn:4} {total.errors:4}")
    if total.ms:
        print(f"  скорость: медиана {statistics.median(total.ms):.0f} мс, "
              f"суммарно {sum(total.ms)/1000:.0f} с на {len(total.ms)} запросов")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="взять первые N примеров подтипа")
    parser.add_argument("--subtype", action="append", help="только эти подтипы")
    parser.add_argument("--model", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    cases = load_bench(args.subtype)
    if args.limit:
        kept: dict[str, int] = {}
        limited = []
        for case in cases:
            if kept.get(case.subtype, 0) < args.limit:
                limited.append(case)
                kept[case.subtype] = kept.get(case.subtype, 0) + 1
        cases = limited

    print(f"примеров: {len(cases)}   модель: {args.model or llm.heavy_model()}")
    started = time.perf_counter()
    with llm.session(model=args.model) as client:
        by_subtype, by_difficulty, mistakes = run(cases, client, verbose=not args.quiet)

    table("ПО ПОДТИПАМ", by_subtype)
    table("ПО СЛОЖНОСТИ", {k: by_difficulty[k] for k in ("easy", "medium", "hard") if k in by_difficulty})
    print(f"\nвсего: {time.perf_counter() - started:.0f} с")

    print(f"\nОШИБКИ — {len(mistakes)} шт., первые 12:")
    for case, predicted, reason in mistakes[:12]:
        kind = "ЛОЖНОЕ " if predicted else "ПРОПУСК"
        print(f"  [{kind} {case.difficulty:6} {case.id}] {reason}")
        print(f"      {case.text[:110]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
