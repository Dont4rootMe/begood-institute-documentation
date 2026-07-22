"""Детектор сокращений v2 — каскад по восьми видам.

Нынешний детектор (`cmp01_abbrev`) даёт F1 1.000 на корпусе заказчика и **0.475** на
независимом бенчмарке из 546 примеров: он закрывает ОДИН вид из восьми — усечения с
точкой. `ЭГДС` 0.005, `б/б` 0.000, `хар-ра` 0.000, `H. pylori` 0.000.

Здесь — замена. Главная идея: **правило не смотрит на точку вообще**. Слово не в словаре
и не в вайтлисте — усечение, есть там точка или нет. Именно поэтому оно видит живой
врачебный стиль «Хр гастрит», «клин и биохим ан крови», «ПЖК развита умеренно», которого
детектор на точках не видит в принципе.

Запуск:  PYTHONPATH=research uv run python research/abbrev_v2.py
"""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

from abbrev_lex import (
    ACCEPTED_MEDICAL,
    defuse_homoglyphs,
    has_abbr_grammeme,
    is_known_vocabulary,
    looks_truncated,
    normalize,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "datasets" / "benchmarks" / "abbreviations"


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    surface: str
    kind: str
    reason: str


# --- Паттерны по видам --------------------------------------------------------

#: Слово из кириллицы/латиницы, возможно с цифрами внутри и точкой на конце.
#: Цифры нужны: `Т4`, `SpO2`, `HbA1c`, `13С-УДТ` — полноценные аббревиатуры, и
#: токенизатор, режущий по цифре, теряет их целиком.
_WORD = re.compile(r"[А-Яа-яЁёA-Za-z][А-Яа-яЁёA-Za-z0-9]*\.?")

#: `б/б`, `в/в`, `п/к`, `р/д` — буквы через слэш без пробелов. Ограничение длины до 3
#: букв с каждой стороны отсекает «и/или» и даты, а требование букв — «120/80».
_SLASH = re.compile(r"\b[А-Яа-яЁё]{1,3}/[А-Яа-яЁё]{1,3}\b")

#: `хар-ра`, `к-рый`, `б-ной`, `гр-н`. Обе половины проверяются по словарю отдельно.
_HYPHEN = re.compile(r"\b[А-Яа-яЁё]{1,6}-[А-Яа-яЁё]{1,6}\b")

#: `и т.д.`, `т.е.`, `и др.`, `т.к.` — общеязыковые составные.
_COMPOUND = re.compile(r"\b(?:и\s+т\.\s*[дп]\.|т\.\s*[екн]\.|и\s+др\.|и\s+пр\.|т\.\s*н\.)", re.I)

#: Латинские сокращения — четыре разных облика, одним паттерном не берутся:
#:   `H. pylori`, `E. coli`     — родовое имя сокращено до инициала;
#:   `q.d.`, `D.S.`, `P.S.`     — цепочка одиночных букв с точками;
#:   `Rp.`, `Sol.`, `Ibid.`     — латинское слово усечено точкой;
#:   `per os`, `in situ`, `Vis` — устойчивые латинские обороты целиком.
#: Полное биномиальное имя («Helicobacter pylori») сокращением НЕ является и сюда
#: намеренно не попадает.
_LATIN_PATTERNS = (
    re.compile(r"\b[A-Z]\.\s*[a-z]{3,}\b"),
    re.compile(r"\b(?:[A-Za-z]\.){2,}"),
    re.compile(r"\b(?:Rp|Sol|Tab|Caps|Ibid|op\.\s*cit|et\s+al|cf|vs|etc|i\.e|e\.g)\.", re.I),
    re.compile(r"\b(?:per\s+os|per\s+rectum|in\s+situ|in\s+vitro|in\s+vivo|ex\s+tempore|"
               r"status\s+localis|St\.\s*loc\.|Vis|OD/OS|Hb[A-Za-z0-9]*|SpO2)\b"),
)

#: Единицы измерения. Спорная категория: в медтексте «20 мг» — норма записи.
_UNIT = re.compile(
    r"(?<=[\d\s])(?:мг|мл|мкг|г|кг|мм|см|л|ед|ме|мин|ч|сут|нед)\b\.?", re.I
)

#: Канцелярские сокращения с точкой, которых нет смысла проверять морфологией.
_CONTRACTIONS = frozenset("г ул д корп стр изд ред пр им обл руб тыс млн проф акад".split())

#: Слова, которые пишутся заглавными и сокращениями НЕ являются.
_CAPS_WORDS = frozenset("не да нет".split())


def _looks_like_initialism(word: str) -> bool:
    """ВСЕ_ЗАГЛАВНЫЕ длиннее одной буквы — инициализм.

    «НЕ ПРОВОДИЛСЯ» набрано капсом и сокращением не является, поэтому слова из
    `_CAPS_WORDS` и всё, что есть в словаре русского, отсеиваются.
    """
    if len(word) < 2 or not word.isupper():
        return False
    low = word.lower()
    if low in _CAPS_WORDS:
        return False
    # Слово, которое существует в русском и просто набрано капсом, — не аббревиатура.
    return not is_known_vocabulary(low) or low in ACCEPTED_MEDICAL


def _is_truncation(word: str) -> bool:
    """Слово обрезано.

    Не «нет в словаре» — этого мало: медицинской лексики в OpenCorpora нет на 59%, и
    такое правило обвиняло `креатинин`, `метформин`, `колоноскопия`. Настоящий признак —
    слово является НАЧАЛОМ какого-то словарного слова и при этом коротко. Подробности
    и замеры — в `abbrev_lex.has_longer_word`.
    """
    return looks_truncated(defuse_homoglyphs(word).rstrip("."))


def detect(text: str, *, include_units: bool = False) -> list[Span]:
    """Все сокращения в тексте. Виды не пересекаются: побеждает более длинный span."""
    clean = normalize(text)
    found: list[Span] = []

    def add(start: int, end: int, kind: str, reason: str) -> None:
        found.append(Span(start, end, clean[start:end], kind, reason))

    for m in _COMPOUND.finditer(clean):
        add(m.start(), m.end(), "compound", "общеязыковое составное сокращение")
    for pattern in _LATIN_PATTERNS:
        for m in pattern.finditer(clean):
            add(m.start(), m.end(), "latin", "латинское сокращение")
    for m in _SLASH.finditer(clean):
        add(m.start(), m.end(), "slash", "сокращение через слэш")
    for m in _HYPHEN.finditer(clean):
        left, _, right = m.group().partition("-")
        # «во-первых», «из-за», «кто-то» — целые слова с дефисом, не сокращения.
        if is_known_vocabulary(m.group().lower()):
            continue
        # Обе половины словарные — но только если обе ДЛИННЫЕ. Иначе отсеивается
        # «Б-ной»: «б» и «ной» формально есть в словаре, хотя вместе это «больной».
        # Настоящее составное слово не начинается с однобуквенной части.
        if (
            len(left) >= 3
            and len(right) >= 3
            and is_known_vocabulary(left.lower())
            and is_known_vocabulary(right.lower())
        ):
            continue
        add(m.start(), m.end(), "hyphen", "слово стянуто через дефис")
    if include_units:
        for m in _UNIT.finditer(clean):
            add(m.start(), m.end(), "unit", "единица измерения сокращена")

    for m in _WORD.finditer(clean):
        word = m.group()
        dotted = word.endswith(".")
        bare = word.rstrip(".")
        low = bare.lower()

        if _looks_like_initialism(bare):
            # Инициал «А.» — точка ЧАСТЬ сокращения, а не пунктуация после него, и
            # эталон размечает её внутри span. Для многобуквенных («ЭГДС») точка, если
            # она есть, обычно завершает предложение — её не берём.
            end = m.end() if (dotted and len(bare) == 1) else m.start() + len(bare)
            add(m.start(), end, "initialism", "аббревиатура из заглавных")
        elif low in _CONTRACTIONS and dotted:
            add(m.start(), m.end(), "contraction", "канцелярское сокращение")
        elif dotted and has_abbr_grammeme(low):
            # ВАЖНО: без проверки на «нет в словаре». Именно омонимы — `см`, `ст`,
            # `мин`, `рт`, `г`, `ч` — в словаре ЕСТЬ, и условие «нет в словаре»
            # закрывало для них эту ветку навсегда. Точка снимает неоднозначность:
            # «см.» это сокращение, «см» без точки может быть чем угодно.
            add(m.start(), m.end(), "truncation", "словарь помечает слово как сокращение")
        elif _is_truncation(word):
            add(m.start(), m.end(), "truncation", "слова нет в словаре — основа без флексии")

    return _resolve_overlaps(found)


def _resolve_overlaps(spans: list[Span]) -> list[Span]:
    """При пересечении побеждает более длинный span, при равенстве — первый найденный."""
    ordered = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    kept: list[Span] = []
    for span in ordered:
        if kept and span.start < kept[-1].end:
            if (span.end - span.start) > (kept[-1].end - kept[-1].start):
                kept[-1] = span
            continue
        kept.append(span)
    return kept


# --- Стенд --------------------------------------------------------------------


@dataclass
class Case:
    id: str
    text: str
    gold: list[tuple[int, int, str]]
    kinds: list[str]
    file: str
    difficulty: str


def load_bench() -> list[Case]:
    cases: list[Case] = []
    for path in sorted(BENCH_DIR.glob("*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            gold = [(a["span"][0], a["span"][1], a["kind"]) for a in o["abbreviations"]]
            cases.append(
                Case(o["id"], o["text"], gold, [a["kind"] for a in o["abbreviations"]],
                     path.name, o.get("difficulty", "?"))
            )
    return cases


def score(detector: Callable[[str], list[Span]], cases: Iterable[Case], *, overlap: bool = False):
    tp = fp = fn = 0
    per_kind: dict[str, list[int]] = {}
    for case in cases:
        got = detector(case.text)
        gold = list(case.gold)
        matched_gold: set[int] = set()
        for span in got:
            hit = None
            for i, (gs, ge, _kind) in enumerate(gold):
                if i in matched_gold:
                    continue
                same = (span.start < ge and gs < span.end) if overlap else (span.start == gs and span.end == ge)
                if same:
                    hit = i
                    break
            if hit is None:
                fp += 1
            else:
                tp += 1
                matched_gold.add(hit)
        for i, (_gs, _ge, kind) in enumerate(gold):
            bucket = per_kind.setdefault(kind, [0, 0])
            bucket[1] += 1
            if i in matched_gold:
                bucket[0] += 1
            else:
                fn += 1
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0,
            "TP": tp, "FP": fp, "FN": fn, "kinds": per_kind}


def prod_detect(text: str) -> list[Span]:
    """Тот же замер, но продуктовой реализацией — чтобы цифры были сопоставимы."""
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    from protocol_quality.light.abbrev_cascade import find as _prod_find
    return [Span(s, e, text[s:e], k, r) for s, e, k, r in _prod_find("examination", text)]


def main() -> int:
    cases = load_bench()
    total_gold = sum(len(c.gold) for c in cases)
    print(f"бенчмарк: {len(cases)} примеров, {total_gold} размеченных сокращений\n")

    for label, det in (("ПРОДУКТ", prod_detect),):
        strict = score(det, cases)
        loose = score(det, cases, overlap=True)
        print(f"=== {label} ===")
        print(f"  STRICT  P={strict['P']:.3f} R={strict['R']:.3f} F1={strict['F1']:.3f}"
              f"   TP={strict['TP']} FP={strict['FP']} FN={strict['FN']}")
        print(f"  OVERLAP P={loose['P']:.3f} R={loose['R']:.3f} F1={loose['F1']:.3f}")
        print("  по видам (recall):")
        for kind, (hit, tot) in sorted(strict["kinds"].items(), key=lambda kv: -kv[1][1]):
            print(f"    {kind:12} {hit:>4}/{tot:<4} = {hit/tot:.3f}")
        print()

    timings = []
    for case in cases:
        t0 = time.perf_counter()
        detect(case.text)
        timings.append((time.perf_counter() - t0) * 1e6)
    print(f"скорость: среднее {statistics.mean(timings):.1f} мкс, "
          f"p95 {sorted(timings)[int(len(timings)*0.95)]:.1f} мкс  (бюджет 100)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
