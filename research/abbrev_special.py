# -*- coding: utf-8 -*-
"""
ВЕТКА 3 — СПЕЦФОРМЫ: latin + compound + contraction + unit.

Детектор построен на одном скомпилированном регулярном выражении, которое
проходит по тексту ровно один раз (`finditer`). Каждая альтернатива содержит
РОВНО ОДНУ захватывающую группу — ту, чей span и возвращается наружу. Это
позволяет диспетчеризовать по `m.lastindex` за O(1) вместо перебора имён групп.

Главная опора — асимметрия позиции числа, замеренная на бенчмарке:

    unit         ЧИСЛО перед сокращением   «120/80 мм рт. ст.», «30 мин», «620 гр.»
    contraction  число ПОСЛЕ сокращения    «п. 4.2», «ч. 1», «ст. 12», «д. 14»

Она разводит омонимы, которые иначе неразличимы: «21 ч. без выходных» (часов,
unit) против «ч. 1 ст. 12» (часть, contraction); «5 г. развести» (грамм) против
«2026 г.» (года).

Экспортирует:
    detect(text, *, units=True, gap_fillers=False) -> list[Span]
"""

from __future__ import annotations

import glob
import json
import os
import re
import time
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Контракт
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    surface: str
    kind: str
    reason: str


# ---------------------------------------------------------------------------
# Строительные блоки
# ---------------------------------------------------------------------------

# Число: целое/дробное, возможно диапазон или дробь через / – —
_NUM = r"\d+(?:[.,]\d+)?(?:\s*[/–—-]\s*\d+(?:[.,]\d+)?)*"

# То, что может стоять между числом и единицей: «1-2 в мес», «120 тыс км»,
# «68 уд. в мин»
_GAP = r"\s*(?:уд\.?\s*)?(?:(?:в|тыс\.?|млн)\s+)?"

_NUMPFX = _NUM + _GAP

# Граница справа: не буква (чтобы «мм» не съело начало «ммоль»)
_NB = r"(?![А-Яа-яЁёA-Za-z])"

# Единицы без точки в surface (символьная запись)
_UNITS_PLAIN = [
    "мм рт. ст.",  # обрабатывается отдельной альтернативой — см. ниже
]

# Порядок важен: длинные раньше коротких (regex берёт первую подошедшую ветку)
_UNIT_SYMBOLIC = [
    r"ммоль/л", r"мкмоль/л", r"мкмоль", r"ммоль",
    r"уд/мин", r"об/мин", r"мл/мин", r"мг/кг", r"мг/сут",
    r"мкг", r"мг", r"мл", r"мм", r"мкм",
    r"кВт", r"МПа", r"кПа", r"ГПа",
    r"Н·м", r"м²", r"м³", r"км", r"кг", r"см", r"дм",
    r"мес", r"нед", r"сут", r"мин", r"сек",
    r"бар", r"°\s?[CСF]", r"%%",  # %% — заглушка, не используется
    r"л", r"м", r"т", r"г",
]

# Единицы, у которых точка входит в surface: «620 гр.», «21 ч.», «5 г.»
# Для них точка опциональна, но если есть — включается в span.
_UNIT_DOTTED = [r"гр", r"ч", r"мин", r"сек", r"мес", r"нед", r"сут"]

# Канцелярские маркеры, за которыми следует НОМЕР
_REF_MARKERS = [
    "корп", "стр", "под", "эт", "оф", "кв", "ст", "гл", "п", "ч", "д", "т", "с",
]

# Пробел в бенчмарке НЕ размечен на этих, хотя лингвистически это сокращения.
# Включаются флагом gap_fillers=True — см. отчёт.
_GAP_FILLER_MARKERS = ["см", "рис", "табл", "прим"]

# Латинские сокращения — ЗАКРЫТЫЙ список.
# Генеративное правило «латиница в кириллическом тексте» здесь не работает:
# в «Rp.: Sol. Nitroglycerini 1%» размечены Rp. и Sol., но НЕ Nitroglycerini.
_LATIN_LEX = [
    r"op\.\s?cit\.", r"et\s+al\.", r"loc\.\s?cit\.",
    r"St\.\s?loc\.", r"Ibid\.", r"N\.\s?B\.", r"P\.\s?S\.", r"D\.\s?S\.",
    r"Rp\.", r"Sol\.", r"Tab\.", r"Ung\.", r"Susp\.", r"Caps\.",
    r"q\.\s?d\.", r"b\.\s?i\.\s?d\.", r"t\.\s?i\.\s?d\.", r"q\.\s?i\.\s?d\.",
    r"p\.\s?r\.\s?n\.", r"s\.\s?o\.\s?s\.",
    r"per\s+os", r"per\s+rectum", r"in\s+situ", r"in\s+vitro", r"in\s+vivo",
    r"ex\s+tempore", r"ad\s+libitum",
    r"HbA1c", r"Hb", r"Ht", r"Rh",
    r"OD/OS", r"OU", r"OD", r"OS", r"Vis",
]

_REASON = {
    "latin": "латинское сокращение в русском тексте",
    "compound": "составное общеязыковое сокращение",
    "contraction": "канцелярское сокращение",
    "unit": "сокращённая единица измерения при числе",
}


# ---------------------------------------------------------------------------
# Сборка мастер-регулярки
# ---------------------------------------------------------------------------
#
# У каждой альтернативы РОВНО ОДНА захватывающая группа — она и есть surface.
# `pre` и `post` потребляются регуляркой, но НЕ попадают в span: так «120 тыс км»
# отдаёт span только на «км», а «ЧСС 68 уд. в мин» — только на «мин», ровно как
# размечено в бенчмарке.

# (имя_группы, вид, pre, body, post)
_RULES: list[tuple[str, str, str, str, str]] = []


def _rule(name: str, kind: str, body: str, pre: str = "", post: str = "") -> None:
    _RULES.append((name, kind, pre, body, post))


# --- 1. compound: составные, самые длинные — идут первыми -------------------
# span включает ведущее «и»/«в», как размечено в бенчмарке: «и т.д.», «в т.ч.»
_rule("cmp_t", "compound",
      r"(?:\b[ИиВв]\s+)?[Тт]\.\s?[дкепнч]\." + r"(?![а-яё])")
_rule("cmp_dr", "compound", r"\b[Ии]\s+др\.")
_rule("cmp_pr", "compound", r"\b[Ии]\s+пр\.")

# --- 2. latin ---------------------------------------------------------------
_rule("lat_lex", "latin",
      r"(?<![A-Za-z0-9])(?:" + "|".join(_LATIN_LEX) + r")(?![A-Za-z0-9])")
# Родовое имя: «H. pylori», «E. coli». Полное «Helicobacter pylori» не подходит
# под шаблон (нужна ОДНА буква с точкой) — именно так оно и размечено.
_rule("lat_genus", "latin", r"(?<![A-Za-z])[A-Z]\.\s?[a-z]{3,}(?![a-z])")

# --- 3. contraction: год / дата + «г.» — ДО единиц, иначе «г» уйдёт в граммы -
_rule("con_year", "contraction", r"(?<=\d)\s?гг?\.(?:\s?р\.)?")
_rule("con_date", "contraction",
      r"(?<=\d\d\.\d\d\.\d\d)\s?г\.|(?<=\d\d\.\d\d\.\d\d\d\d)\s?г\.")

# --- 4. unit ----------------------------------------------------------------
# «мм рт. ст.» — многотокенная единица, ловится целиком
_rule("u_mmhg", "unit", r"(?<=\d)\s?мм\s?рт\.\s?ст\.")
_rule("u_mmhg2", "unit", r"(?<=\d\s)мм\s?рт\.\s?ст\.")

# единицы с точкой в surface; точка обязательна, число слева
_rule("u_dot", "unit",
      r"(?<=\d)\s?(?:гр|ч|г)\.(?!\s*\d)(?![а-яё])")
_rule("u_dot2", "unit",
      r"(?<=\d\s)(?:гр|ч|г)\.(?!\s*\d)(?![а-яё])")

# «в мин», «в сут», «четырежды в сут» — числа рядом может не быть
_rule("u_vmin", "unit", r"(?<=\bв\s)(?:мин|сут|мес|нед)(?![а-яё])")

# основная масса: ЧИСЛО [пробел|«в»|«тыс»] ЕДИНИЦА
_rule("u_sym", "unit",
      r"(?<=\d)" + _GAP + r"(?:" + "|".join(_UNIT_SYMBOLIC[:-4]) + r")" + _NB)
_rule("u_short", "unit",
      r"(?<=\d)\s?(?:км|кг|см|дм|мл|мм|л|м|т)" + _NB + r"(?!\s*\d)")

# --- 5. contraction: ref-маркер + НОМЕР ------------------------------------
_rule("con_ref", "contraction",
      r"\b(?:" + "|".join(_REF_MARKERS) + r")\.(?=\s?\d)")
_rule("con_no", "contraction", r"№(?=\s?\d)")

# --- 6. contraction: маркер + ИМЯ СОБСТВЕННОЕ -------------------------------
_rule("con_ul", "contraction", r"\bул\.(?=\s?[А-ЯЁ])")
_rule("con_gorod", "contraction", r"\bг\.(?=\s?[А-ЯЁ][а-яё]{2,})")
_rule("con_M", "contraction", r"\bМ\.(?=\s?:)")
_rule("con_metro", "contraction", r"\bм\.(?=\s?[«\"])")

# --- 7. contraction: недвижимость ------------------------------------------
_rule("con_kv", "contraction", r"(?<=комн\.\s)кв\.")
_rule("con_et", "contraction", r"(?<=\d/\d\s)эт\.|(?<=\d/\d\d\s)эт\.")

# --- 8. contraction: гр-н / гр-ка ------------------------------------------
_rule("con_grn", "contraction", r"\b[Гг]р-(?:нин|н|ка|не|ном|нки)(?![а-яё])")

# --- 9. заполнители пробелов бенчмарка (по умолчанию ВЫКЛ) ------------------
_GAP_RULES: list[tuple[str, str, str]] = [
    ("gap_ref", "contraction",
     r"\b(?:" + "|".join(_GAP_FILLER_MARKERS) + r")\.(?=\s?\d)"),
]


def _compile(rules: list[tuple[str, str, str]]):
    parts = [_alt(name, pat) for name, _kind, pat in rules]
    rx = re.compile("|".join(parts))
    # группа N (1-based) -> (kind, reason)
    kinds: dict[int, tuple[str, str]] = {}
    for i, (name, kind, _pat) in enumerate(rules, start=1):
        kinds[i] = (kind, _REASON[kind])
    return rx, kinds


_RX, _KINDS = _compile(_RULES)
_RX_GAP, _KINDS_GAP = _compile(_RULES + _GAP_RULES)


# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------

_UNIT_KIND = "unit"


def detect(text: str, *, units: bool = True, gap_fillers: bool = False) -> list[Span]:
    """
    Находит спецформы: латинские, составные, канцелярские сокращения и единицы.

    units=False       — не возвращать kind="unit" (см. отчёт: в медтексте
                        «20 мг» это норма записи, а не дефект оформления;
                        решение продуктовое, поэтому вынесено во флаг).
    gap_fillers=True  — добавить «см. 4», «рис. 4», «табл. 2»: лингвистически
                        это сокращения, но в бенчмарке они не размечены.
    """
    rx, kinds = (_RX_GAP, _KINDS_GAP) if gap_fillers else (_RX, _KINDS)
    out: list[Span] = []
    for m in rx.finditer(text):
        gi = m.lastindex
        if gi is None:
            continue
        kind, reason = kinds[gi]
        if kind == _UNIT_KIND and not units:
            continue
        s, e = m.span(gi)
        # хвостовые пробелы в span не отдаём (шаблоны вида «\s?г\.» их не
        # захватывают, но страхуемся)
        surface = text[s:e]
        ls = len(surface) - len(surface.lstrip())
        if ls:
            s += ls
            surface = text[s:e]
        if not surface:
            continue
        out.append(Span(s, e, surface, kind, reason))
    out.sort(key=lambda sp: (sp.start, -sp.end))
    # снятие вложенных/пересекающихся (первый по позиции и длине выигрывает)
    res: list[Span] = []
    last_end = -1
    for sp in out:
        if sp.start >= last_end:
            res.append(sp)
            last_end = sp.end
    for sp in res:
        assert text[sp.start:sp.end] == sp.surface, (text, sp)
    return res


# ---------------------------------------------------------------------------
# Оценка (abbrev_eval.py автором фундамента не создан — реализовано локально)
# ---------------------------------------------------------------------------

_BENCH = "/Users/artemon/projects/BeGood-doc-inspect/datasets/benchmarks/abbreviations"
MY_KINDS = {"latin", "compound", "contraction", "unit"}


def load_benchmark(path: str = _BENCH):
    rows = []
    for f in sorted(glob.glob(os.path.join(path, "*.jsonl"))):
        fn = os.path.basename(f)
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append((fn, json.loads(line)))
    return rows


def _prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _match(pred, gold, strict: bool):
    """Жадное сопоставление. Возвращает (tp, matched_pred_idx, matched_gold_idx)."""
    used_g, used_p = set(), set()
    for pi, ps in enumerate(pred):
        for gi, gs in enumerate(gold):
            if gi in used_g:
                continue
            if strict:
                ok = ps[0] == gs[0] and ps[1] == gs[1]
            else:
                ok = ps[0] < gs[1] and gs[0] < ps[1]
            if ok:
                used_g.add(gi)
                used_p.add(pi)
                break
    return len(used_g), used_p, used_g


def evaluate(rows, *, units=True, gap_fillers=False, restrict_to_my_kinds=True):
    """
    restrict_to_my_kinds=True  — золото ограничено моими 4 видами (моя ветка).
    restrict_to_my_kinds=False — золото = ВСЕ виды (системный взгляд: находка,
                                 размеченная как truncation, не FP для сборки).
    """
    agg = {}
    for strict in (True, False):
        tp = fp = fn = 0
        per_kind = {}
        per_file = {}
        fps = []
        for fn_name, r in rows:
            text = r["text"]
            gold_all = r["abbreviations"]
            gold = [a for a in gold_all
                    if (a["kind"] in MY_KINDS if restrict_to_my_kinds else True)]
            if not units:
                gold = [a for a in gold if a["kind"] != "unit"]
            gold_sp = [tuple(a["span"]) for a in gold]
            pred = detect(text, units=units, gap_fillers=gap_fillers)
            pred_sp = [(p.start, p.end) for p in pred]
            m, used_p, used_g = _match(pred_sp, gold_sp, strict)
            tp += m
            fp += len(pred_sp) - len(used_p)
            fn += len(gold_sp) - m
            pf = per_file.setdefault(fn_name, [0, 0, 0])
            pf[0] += m
            pf[1] += len(pred_sp) - len(used_p)
            pf[2] += len(gold_sp) - m
            for gi, a in enumerate(gold):
                k = per_kind.setdefault(a["kind"], [0, 0])
                k[1] += 1
                if gi in used_g:
                    k[0] += 1
            if not strict:
                for pi, p in enumerate(pred):
                    if pi not in used_p:
                        fps.append((fn_name, r["id"], p, text))
        agg["strict" if strict else "overlap"] = {
            "tp": tp, "fp": fp, "fn": fn, "prf": _prf(tp, fp, fn),
            "per_kind": per_kind, "per_file": per_file, "fps": fps,
        }
    return agg


def _bar(label, tp, fp, fn):
    p, r, f = _prf(tp, fp, fn)
    return f"  {label:<22} P={p:.3f}  R={r:.3f}  F1={f:.3f}   tp={tp:<4} fp={fp:<4} fn={fn}"


def report():
    rows = load_benchmark()
    print(f"бенчмарк: {len(rows)} примеров, "
          f"{sum(len(r['abbreviations']) for _, r in rows)} аннотаций")

    for units in (True, False):
        tag = "С ЮНИТАМИ" if units else "БЕЗ ЮНИТОВ"
        print("\n" + "=" * 78)
        print(f"  {tag}   (detect(text, units={units}))")
        print("=" * 78)
        a = evaluate(rows, units=units)
        for mode in ("strict", "overlap"):
            d = a[mode]
            print(_bar(mode.upper() + " (моё золото)", d["tp"], d["fp"], d["fn"]))
        d = a["overlap"]
        print("\n  recall по видам (OVERLAP):")
        for k in sorted(d["per_kind"]):
            got, tot = d["per_kind"][k]
            print(f"    {k:<13} R={got/tot:.3f}   {got}/{tot}")
        print("\n  по файлам (OVERLAP):")
        for f in sorted(d["per_file"]):
            tp, fp, fn = d["per_file"][f]
            p, r, f1 = _prf(tp, fp, fn)
            print(f"    {f:<24} P={p:.3f} R={r:.3f} F1={f1:.3f}  tp={tp} fp={fp} fn={fn}")

        sysd = evaluate(rows, units=units, restrict_to_my_kinds=False)
        so = sysd["overlap"]
        print(f"\n  FP против ВСЕГО золота (системный взгляд): {so['fp']}"
              f"   -> precision={_prf(so['tp'], so['fp'], 0)[0]:.3f}")

    print("\n" + "=" * 78)
    print("  ЛОЖНЫЕ СРАБАТЫВАНИЯ (OVERLAP, золото = ВСЕ виды, units=True)")
    print("=" * 78)
    sysd = evaluate(rows, units=True, restrict_to_my_kinds=False)
    fps = sysd["overlap"]["fps"]
    print(f"  всего: {len(fps)}")
    for fn_name, rid, p, text in fps:
        ctx = text[max(0, p.start - 34):p.start] + " >>>" + p.surface + "<<< " \
              + text[p.end:p.end + 26]
        print(f"    [{p.kind:<11}] {p.surface!r:<14} {rid:<22} …{ctx}…")

    # --- скорость ---
    print("\n" + "=" * 78)
    print("  СКОРОСТЬ")
    print("=" * 78)
    texts = [r["text"] for _, r in rows]
    avg = sum(len(t) for t in texts) / len(texts)
    sample = max(texts, key=lambda t: abs(len(t) - 400))
    sample = min(texts, key=lambda t: abs(len(t) - 400))

    t0 = time.perf_counter()
    detect(sample)
    cold = (time.perf_counter() - t0) * 1e6

    N = 2000
    t0 = time.perf_counter()
    for _ in range(N):
        detect(sample)
    warm = (time.perf_counter() - t0) / N * 1e6

    t0 = time.perf_counter()
    for t in texts:
        detect(t)
    corpus = (time.perf_counter() - t0) / len(texts) * 1e6

    print(f"  средняя длина текста в бенчмарке: {avg:.0f} символов")
    print(f"  холодный (первый вызов, {len(sample)} симв.):  {cold:8.1f} мкс")
    print(f"  тёплый   ({len(sample)} симв., n={N}):        {warm:8.1f} мкс")
    print(f"  весь бенчмарк, среднее на текст:      {corpus:8.1f} мкс")
    print(f"  бюджет ветки ~30 мкс -> {'ВЛЕЗАЕТ' if warm < 30 else 'НЕ ВЛЕЗАЕТ'}")

    # импорт/компиляция регулярки
    print(f"  компиляция регулярки: разово при импорте модуля")


if __name__ == "__main__":
    report()
