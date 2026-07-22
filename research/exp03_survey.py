"""Experiment 03 — linguistic survey: what a FILLED section looks like, in numbers.

The corpus is degenerate: "absent" is always a literally empty cell, so `strip() == ""`
scores 1.000 and nothing can be learned from the positive class. This script therefore
measures the NEGATIVE class instead — the 2000+ filled sections — and asks which surface
features could ever separate "filled" from "semantically empty but non-blank", the case
the corpus does not contain but the test split might.

Everything here is descriptive. No detector is proposed and no metric is claimed; the
output is the evidence a detector would have to survive.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict

from corpus import CRITERIA, Protocol, load_protocols

WORD = re.compile(r"[а-яёА-ЯЁa-zA-Z]+")
#: Sentence-ish: terminal punctuation OR a hard line break, both are separators here.
SENT_SPLIT = re.compile(r"[.!?;…]+|\n+")

#: Hand-built, because pymorphy/NLTK are not available and must not be added.
#: Function words only — nothing that could carry clinical meaning.
STOPWORDS = frozenset("""
а без более больше будет была были было быть в вам вас весь во вот все всего всех всю вы
где да для до его ее её ей ему если есть еще ещё же за и из или им их к как кг когда кто
ли мг мл мм на над нам нас не него нее неё ней нем нём нет ни них но о об однако он она
они оно от очень по под при про раз с со так также такие такой там те тем то того тоже
той только том тот ту ты у уже чем что чтобы эта эти это этой этом этот я
мы наш наша быть будут может можно нужно
""".split())


def tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]


def pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:5.1f}%" if whole else "    —"


def quantiles(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)

    def q(p: float) -> int:
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))]

    return {
        "min": ordered[0],
        "p10": q(0.10),
        "p50": q(0.50),
        "p90": q(0.90),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


# ---------------------------------------------------------------- negation probes
#: Each probe is (name, compiled pattern). Word-boundary for particles so that "не"
#: does not fire inside "неприятный" and "без" not inside "безболезненный" — the
#: charitable reading of a negation rule, which makes the failure numbers a lower bound.
NEGATIONS: list[tuple[str, re.Pattern[str]]] = [
    ("не", re.compile(r"(?<![а-яё])не(?![а-яё])", re.I)),
    ("нет", re.compile(r"(?<![а-яё])нет(?![а-яё])", re.I)),
    ("без", re.compile(r"(?<![а-яё])без(?![а-яё])", re.I)),
    ("отсутств*", re.compile(r"отсутств", re.I)),
    ("отриц*", re.compile(r"отриц", re.I)),
]
ANY_NEGATION = re.compile(
    r"(?<![а-яё])не(?![а-яё])|(?<![а-яё])нет(?![а-яё])|(?<![а-яё])без(?![а-яё])"
    r"|отсутств|отриц",
    re.I,
)
#: The naive reading a rule-writer actually reaches for first: substring, no boundaries.
NEG_SUBSTRING = re.compile(r"не|нет|без|отсутств|отриц", re.I)


# ---------------------------------------------------------------- style probes
STYLE: list[tuple[str, re.Pattern[str]]] = [
    ("перенос по слогам «-\\n»", re.compile(r"[а-яё]-\n[а-яё]", re.I)),
    ("перевод строки внутри", re.compile(r"\n")),
    ("сокращение с точкой (напр. «мес.»)", re.compile(r"(?<![а-яё])[а-яё]{1,4}\.\s")),
    ("косая черта («б/о», «в/в»)", re.compile(r"[а-яё]/[а-яё]", re.I)),
    ("дробное число через запятую", re.compile(r"\d,\d")),
    ("дата ДД.ММ.ГГГГ", re.compile(r"\d{2}\.\d{2}\.\d{4}")),
    ("нет точки в конце (обрыв)", re.compile(r"[а-яёa-z0-9)]\s*$", re.I)),
    ("СЛОВО ЦЕЛИКОМ КАПСОМ", re.compile(r"(?<![А-ЯЁA-Z])[А-ЯЁ]{3,}(?![а-яё])")),
    ("двойной пробел", re.compile(r"  ")),
]


def main() -> int:
    protocols = load_protocols()
    refs = [p for p in protocols if p.source == "реальный"]
    synth = [p for p in protocols if p.source != "реальный"]
    print(f"корпус: {len(protocols)} строк  |  реальных {len(refs)}  |  синтетика {len(synth)}")
    print(f"решений: {len(protocols) * len(CRITERIA)}")

    filled: dict[str, list[tuple[Protocol, str]]] = defaultdict(list)
    empty: dict[str, int] = defaultdict(int)
    for p in protocols:
        for c in CRITERIA:
            text = p.text(c).strip()
            (filled[c].append((p, text)) if text else empty.__setitem__(c, empty[c] + 1))

    # ------------------------------------------------------------------ 1. длины
    section("1. ДЛИНЫ, ПРЕДЛОЖЕНИЯ, ТОКЕНЫ — по заполненным разделам")
    print(f"{'критерий':30} {'зап.':>5} {'пуст':>5} "
          f"{'len:min':>7} {'p10':>5} {'p50':>5} {'p90':>5} {'max':>5} "
          f"{'tok:min':>7} {'p50':>4} {'sent:min':>8} {'p50':>4}")
    print("-" * 116)
    for c in CRITERIA:
        rows = filled[c]
        lens = quantiles([len(t) for _, t in rows])
        toks = quantiles([len(tokens(t)) for _, t in rows])
        sents = quantiles([len(sentences(t)) for _, t in rows])
        print(f"{c:30} {len(rows):5} {empty[c]:5} "
              f"{lens['min']:7} {lens['p10']:5} {lens['p50']:5} {lens['p90']:5} {lens['max']:5} "
              f"{toks['min']:7} {toks['p50']:4} {sents['min']:8} {sents['p50']:4}")

    print("\n  САМЫЕ КОРОТКИЕ ЗАПОЛНЕННЫЕ (нижняя граница, ниже которой порог начнёт ломать):")
    for c in CRITERIA:
        shortest = sorted(filled[c], key=lambda r: len(r[1]))[:4]
        print(f"\n  {c}:")
        for p, t in shortest:
            print(f"     {len(t):4}с {len(tokens(t)):2}т  №{p.number:>4} {t!r}")

    # ------------------------------------------------------------------ 2. отрицания
    section("2. ОТРИЦАНИЯ В ЗАПОЛНЕННЫХ РАЗДЕЛАХ  ← ключевой вопрос")
    print(f"{'критерий':30} {'n':>5} " + " ".join(f"{name:>10}" for name, _ in NEGATIONS)
          + f" {'ЛЮБОЕ':>7} {'подстр.':>8}")
    print("-" * 116)
    totals = Counter()
    total_n = 0
    for c in CRITERIA:
        rows = filled[c]
        total_n += len(rows)
        cells = []
        for name, pat in NEGATIONS:
            hits = sum(1 for _, t in rows if pat.search(t))
            totals[name] += hits
            cells.append(pct(hits, len(rows)))
        any_hits = sum(1 for _, t in rows if ANY_NEGATION.search(t))
        sub_hits = sum(1 for _, t in rows if NEG_SUBSTRING.search(t))
        totals["ЛЮБОЕ"] += any_hits
        totals["подстр."] += sub_hits
        print(f"{c:30} {len(rows):5} " + " ".join(f"{v:>10}" for v in cells)
              + f" {pct(any_hits, len(rows)):>7} {pct(sub_hits, len(rows)):>8}")
    print("-" * 116)
    print(f"{'ВСЕГО':30} {total_n:5} "
          + " ".join(f"{pct(totals[n], total_n):>10}" for n, _ in NEGATIONS)
          + f" {pct(totals['ЛЮБОЕ'], total_n):>7} {pct(totals['подстр.'], total_n):>8}")

    print("\n  ПРИМЕРЫ: заполненные разделы с отрицанием (эталон: РАЗДЕЛ ПРИСУТСТВУЕТ)")
    for c in CRITERIA:
        hits = [(p, t) for p, t in filled[c] if ANY_NEGATION.search(t)]
        if not hits:
            continue
        print(f"\n  {c} — {len(hits)}/{len(filled[c])}:")
        for p, t in sorted(hits, key=lambda r: len(r[1]))[:3]:
            print(f"     №{p.number:>4} {t[:150]!r}")

    # раздел, который ЦЕЛИКОМ отрицание — единственный честно опасный случай
    print("\n  РАЗДЕЛЫ, СОСТОЯЩИЕ ПОЧТИ ЦЕЛИКОМ ИЗ ОТРИЦАНИЯ (<=6 токенов и есть отрицание):")
    found = False
    for c in CRITERIA:
        for p, t in filled[c]:
            if len(tokens(t)) <= 6 and ANY_NEGATION.search(t):
                print(f"     {c:30} №{p.number:>4} {t!r}")
                found = True
    if not found:
        print("     — таких нет ни одного")

    # Отрицание В НАЧАЛЕ раздела — форма, которую приняла бы настоящая заглушка
    # («Не проводились.», «Не назначено.»). Отличать её от отрицания в середине
    # клинического описания — единственный способ выжить.
    print("\n  ОТРИЦАНИЕ В ПЕРВЫХ 3 ТОКЕНАХ (форма настоящей заглушки):")
    for c in CRITERIA:
        opener = [
            (p, t) for p, t in filled[c]
            if ANY_NEGATION.search(" ".join(tokens(t)[:3]))
        ]
        print(f"     {c:30} {len(opener):4}/{len(filled[c]):4} = {pct(len(opener), len(filled[c]))}")
        for p, t in opener[:2]:
            print(f"          №{p.number:>4} {t[:110]!r}")

    print("\n  ОТРИЦАНИЯ ОТДЕЛЬНО ПО ИСТОЧНИКУ (доля заполненных разделов с любым отрицанием):")
    print(f"{'критерий':30} {'реальные':>18} {'синтетика':>18}")
    for c in CRITERIA:
        rows = filled[c]
        r = [(p, t) for p, t in rows if p.source == "реальный"]
        s = [(p, t) for p, t in rows if p.source != "реальный"]
        rh = sum(1 for _, t in r if ANY_NEGATION.search(t))
        sh = sum(1 for _, t in s if ANY_NEGATION.search(t))
        print(f"{c:30} {f'{rh}/{len(r)}':>10}{pct(rh, len(r)):>8}"
              f" {f'{sh}/{len(s)}':>10}{pct(sh, len(s)):>8}")

    print("\n  ЧАСТОТНЫЕ КОНТЕКСТЫ ОТРИЦАНИЙ (окно вокруг совпадения, топ-10 по корпусу):")
    contexts: Counter = Counter()
    for c in CRITERIA:
        for _, t in filled[c]:
            for m in ANY_NEGATION.finditer(t):
                window = re.sub(r"\s+", " ", t[max(0, m.start() - 26):m.end() + 16])
                contexts[window.strip()] += 1
    for window, k in contexts.most_common(10):
        print(f"     {k:4}x …{window}…")

    # ------------------------------------------------------------------ 3. лексика
    section("3. ЛЕКСИЧЕСКОЕ ЯДРО: 25 самых частых содержательных слов")
    for c in CRITERIA:
        counter = Counter()
        for _, t in filled[c]:
            counter.update(w for w in tokens(t) if w not in STOPWORDS and len(w) >= 3)
        n = len(filled[c])
        top = counter.most_common(25)
        print(f"\n  {c}  (n={n}, уникальных слов {len(counter)})")
        for i in range(0, len(top), 5):
            print("     " + "  ".join(f"{w}:{k}" for w, k in top[i:i + 5]))
        # покрытие: сколько разделов содержат хотя бы одно слово из топ-25
        core = {w for w, _ in top}
        covered = sum(1 for _, t in filled[c] if core & set(tokens(t)))
        print(f"     покрытие топ-25: {covered}/{n} = {pct(covered, n)} разделов")

    # ------------------------------------------------------------------ 4. однословные
    section("4. РАЗДЕЛЫ ИЗ ОДНОГО ТОКЕНА")
    any_single = False
    for c in CRITERIA:
        singles = [(p, t) for p, t in filled[c] if len(tokens(t)) == 1]
        if not singles:
            continue
        any_single = True
        counter = Counter(t for _, t in singles)
        print(f"\n  {c}: {len(singles)} шт., {len(counter)} различных")
        for t, k in counter.most_common(12):
            print(f"     {k:4}x {t!r}")
    if not any_single:
        print("  — однословных разделов в корпусе нет")

    print("\n  Разделы из 2 токенов (следующая ступень):")
    for c in CRITERIA:
        pairs = Counter(t for _, t in filled[c] if len(tokens(t)) == 2)
        if pairs:
            print(f"     {c}: {sum(pairs.values())} шт. — "
                  + ", ".join(f"{t!r}x{k}" for t, k in pairs.most_common(5)))

    # ------------------------------------------------------------------ 5. реальные
    section("5. РЕАЛЬНЫЕ (9 reference) ПРОТИВ СИНТЕТИКИ — стилевые маркеры")
    ref_cells = [(p, p.text(c).strip()) for p in refs for c in CRITERIA if p.text(c).strip()]
    syn_cells = [(p, p.text(c).strip()) for p in synth for c in CRITERIA if p.text(c).strip()]
    print(f"  заполненных ячеек: реальные {len(ref_cells)}, синтетика {len(syn_cells)}\n")
    print(f"{'маркер':38} {'реальные':>10} {'синтетика':>10}")
    print("-" * 62)
    for name, pat in STYLE:
        r = sum(1 for _, t in ref_cells if pat.search(t))
        s = sum(1 for _, t in syn_cells if pat.search(t))
        print(f"{name:38} {pct(r, len(ref_cells)):>10} {pct(s, len(syn_cells)):>10}")

    for label, cells in (("реальные", ref_cells), ("синтетика", syn_cells)):
        lens = quantiles([len(t) for _, t in cells])
        toks = quantiles([len(tokens(t)) for _, t in cells])
        print(f"\n  {label}: длина p50={lens['p50']} среднее={lens['mean']:.0f} max={lens['max']}"
              f" | токенов p50={toks['p50']} среднее={toks['mean']:.1f}")

    print("\n  ДОСЛОВНЫЕ ЦИТАТЫ ИЗ РЕАЛЬНЫХ ПРОТОКОЛОВ:")
    quoted = 0
    for p in refs:
        for c in CRITERIA:
            t = p.text(c).strip()
            if not t or quoted >= 10:
                continue
            interesting = any(pat.search(t) for name, pat in STYLE[:4])
            if interesting:
                print(f"\n     [{c}] №{p.number}")
                print(f"     {t[:240]!r}")
                quoted += 1

    # заполненность разделов у реальных против синтетики
    print("\n  ДОЛЯ ПУСТЫХ РАЗДЕЛОВ:")
    print(f"{'критерий':30} {'реальные':>18} {'синтетика':>18}")
    for c in CRITERIA:
        r = sum(1 for p in refs if not p.text(c).strip())
        s = sum(1 for p in synth if not p.text(c).strip())
        print(f"{c:30} {f'{r}/{len(refs)}':>10}{pct(r, len(refs)):>8}"
              f" {f'{s}/{len(synth)}':>10}{pct(s, len(synth)):>8}")

    # ------------------------------------------------------------------ 6. повторы
    section("6. ДОСЛОВНЫЕ ПОВТОРЫ ТЕКСТА РАЗДЕЛА (следы шаблона)")
    print(f"{'критерий':30} {'заполн.':>8} {'уникальных':>11} {'доля уник.':>11} "
          f"{'в дублях':>9} {'макс.повтор':>12}")
    print("-" * 90)
    dup_detail: dict[str, Counter] = {}
    for c in CRITERIA:
        counter = Counter(t for _, t in filled[c])
        dup_detail[c] = counter
        n = len(filled[c])
        uniq = len(counter)
        in_dups = sum(k for t, k in counter.items() if k > 1)
        top = counter.most_common(1)[0][1] if counter else 0
        print(f"{c:30} {n:8} {uniq:11} {pct(uniq, n):>11} {pct(in_dups, n):>9} {top:12}")

    for c in CRITERIA:
        top = [(t, k) for t, k in dup_detail[c].most_common(8) if k > 1]
        if not top:
            print(f"\n  {c}: дословных повторов нет")
            continue
        print(f"\n  {c} — самые частые дословные тексты:")
        for t, k in top:
            print(f"     {k:4}x {t[:130]!r}")

    # то же на уровне первых 40 символов — ловит «шаблон с подстановкой»
    print("\n  ШАБЛОННЫЕ ЗАЧИНЫ (первые 40 символов, топ-5 на критерий):")
    for c in CRITERIA:
        heads = Counter(t[:40] for _, t in filled[c])
        n = len(filled[c])
        top = [(h, k) for h, k in heads.most_common(5) if k > 1]
        if not top:
            continue
        print(f"\n  {c} (n={n}):")
        for h, k in top:
            print(f"     {k:4}x ({pct(k, n).strip()}) {h!r}")

    return 0


def section(title: str) -> None:
    print(f"\n\n{'=' * 100}\n{title}\n{'=' * 100}")


if __name__ == "__main__":
    sys.exit(main())
