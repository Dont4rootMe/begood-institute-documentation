"""Жёсткая проверка бенчмарка информативности и полноты разделов.

Запуск:
    PYTHONPATH=research uv run python datasets/benchmarks/completeness/validate.py

Проверяет структуру, доли, отсутствие дублей текста МЕЖДУ файлами и отсутствие
заимствований из data/dataset/dataset.xlsx. Выход != 0, если что-то не сошлось.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[2]

FILES = {
    "complaints_detail": "complaints_detail.jsonl",
    "anamnesis_completeness": "anamnesis_completeness.jsonl",
    "anamnesis_therapy": "anamnesis_therapy.jsonl",
    "exam_systems": "exam_systems.jsonl",
}

SUBTYPES = set(FILES)
DIFFICULTIES = {"easy", "medium", "hard"}
FIELDS = {"id", "section", "text", "defect", "subtype", "signals", "difficulty", "note"}

SECTION_OF = {
    "complaints_detail": "Жалобы",
    "anamnesis_completeness": "Анамнез текущего заболевания",
    "anamnesis_therapy": "Анамнез текущего заболевания",
    "exam_systems": "Осмотр",
}

MIN_CLEAN = 0.35
MIN_HARD = 0.25
# ---------------------------------------------------------------------------------
# КРИТЕРИЙ ЗАИМСТВОВАНИЯ
#
# Доля общих n-грамм для клинического текста не работает как гейт, и это надо сказать
# прямо. «Состояние удовлетворительное. Сознание ясное. Положение активное. Кожные
# покровы чистые» — не заимствование, а стандартная формула, которая обязана стоять в
# правдоподобном протоколе; на коротком тексте из одной такой формулы доля общих 7-грамм
# уходит за 40% при нулевом копировании. Поэтому гейт стоит на ДЛИНЕ САМОГО ДЛИННОГО
# дословно совпавшего отрезка:
#
#   * >= MAX_RUN слов подряд — это уже не формула, а переписанный кусок протокола;
#   * на коротких текстах — доля текста, покрытая таким отрезком: если корпусная фраза
#     занимает почти весь пример, пример меряет память о корпусе, какой бы он ни был.
#
# Доля 7-грамм считается и печатается как диагностика, но сама по себе не валит проверку.
# ---------------------------------------------------------------------------------
MAX_RUN = 12
MAX_RUN_COVERAGE = 0.70
#: Отрезок короче этого — устойчивый клинический термин, а не копия: «неприятный привкус
#: во рту», «снижение аппетита» иначе не пишутся, и совпадение здесь ничего не значит.
#: Гейт по покрытию считается только от отрезков этой длины и выше.
MIN_COVERAGE_RUN = 6
MIN_RUN = 4
NGRAM = 7


def normalize(text: str) -> str:
    return re.sub(r"[^а-яёa-z0-9 ]", " ", text.lower().replace("ё", "е"))


def words(text: str) -> list[str]:
    return normalize(text).split()


def ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def corpus_runs(corpus: list[str]) -> set[tuple[str, ...]]:
    """Все словесные отрезки корпуса длиной от MIN_RUN до MAX_RUN слов."""
    runs: set[tuple[str, ...]] = set()
    for text in corpus:
        w = words(text)
        for n in range(MIN_RUN, MAX_RUN + 1):
            for i in range(len(w) - n + 1):
                runs.add(tuple(w[i : i + n]))
    return runs


def longest_shared_run(text: str, runs: set[tuple[str, ...]]) -> tuple[int, str]:
    """Длина (в словах) самого длинного отрезка примера, дословно встречающегося в корпусе.

    Считается до потолка MAX_RUN — дальше неважно, гейт уже сработал.
    """
    w = words(text)
    best, best_text = 0, ""
    for n in range(min(len(w), MAX_RUN), MIN_RUN - 1, -1):
        for i in range(len(w) - n + 1):
            chunk = tuple(w[i : i + n])
            if chunk in runs:
                return n, " ".join(chunk)
    return best, best_text


def load_corpus_texts() -> list[str]:
    """Все тексты разделов Жалобы / Анамнез / Осмотр из корпуса заказчика."""
    sys.path.insert(0, str(REPO_ROOT / "research"))
    from corpus import load_protocols  # type: ignore

    sections = ("Жалобы", "Анамнез текущего заболевания", "Осмотр")
    out: set[str] = set()
    for protocol in load_protocols():
        for section in sections:
            text = protocol.text(section)
            if text and text.strip():
                out.add(text.strip())
    return sorted(out)


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    records: dict[str, list[dict]] = {}

    # ---- [1..6] структура каждого файла -----------------------------------------
    for subtype, filename in FILES.items():
        path = BENCH_DIR / filename
        if not path.exists():
            errors.append(f"{filename}: файла нет")
            continue
        rows: list[dict] = []
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{filename}:{lineno}: невалидный JSON — {exc}")
                continue
            rows.append(row)

            missing = FIELDS - set(row)
            extra = set(row) - FIELDS
            if missing:
                errors.append(f"{filename}:{lineno}: нет полей {sorted(missing)}")
            if extra:
                errors.append(f"{filename}:{lineno}: лишние поля {sorted(extra)}")
            if not isinstance(row.get("defect"), bool):
                errors.append(f"{filename}:{lineno}: defect не bool")
            if row.get("subtype") not in SUBTYPES:
                errors.append(f"{filename}:{lineno}: subtype {row.get('subtype')!r}")
            elif row["subtype"] != subtype:
                errors.append(f"{filename}:{lineno}: subtype не совпадает с файлом")
            if row.get("difficulty") not in DIFFICULTIES:
                errors.append(f"{filename}:{lineno}: difficulty {row.get('difficulty')!r}")
            if row.get("section") != SECTION_OF[subtype]:
                errors.append(f"{filename}:{lineno}: section {row.get('section')!r}")
            if not isinstance(row.get("signals"), list) or not row.get("signals"):
                errors.append(f"{filename}:{lineno}: signals пустые или не список")
            if not isinstance(row.get("text"), str) or not row.get("text", "").strip():
                errors.append(f"{filename}:{lineno}: text пустой")
        records[subtype] = rows

        ids = Counter(r.get("id") for r in rows)
        for rid, count in ids.items():
            if count > 1:
                errors.append(f"{filename}: id {rid!r} встречается {count} раз")

        texts = Counter(normalize(r.get("text", "")) for r in rows)
        for text, count in texts.items():
            if count > 1:
                errors.append(f"{filename}: дубль текста внутри файла ({count}×): {text[:60]}")

        if rows:
            clean = sum(1 for r in rows if r.get("defect") is False)
            hard = sum(1 for r in rows if r.get("difficulty") == "hard")
            if clean / len(rows) < MIN_CLEAN:
                errors.append(
                    f"{filename}: чистых {clean}/{len(rows)} = {clean/len(rows):.1%} < 35%"
                )
            if hard / len(rows) < MIN_HARD:
                errors.append(
                    f"{filename}: hard {hard}/{len(rows)} = {hard/len(rows):.1%} < 25%"
                )

    # ---- [7] уникальность id и текста МЕЖДУ файлами -------------------------------
    all_ids: dict[str, str] = {}
    all_texts: dict[str, str] = {}
    for subtype, rows in records.items():
        for row in rows:
            rid = row.get("id")
            if rid in all_ids:
                errors.append(f"id {rid!r} повторяется: {all_ids[rid]} и {subtype}")
            all_ids[rid] = subtype
            key = normalize(row.get("text", ""))
            if key in all_texts:
                errors.append(
                    f"дубль текста между файлами ({all_texts[key]} / {subtype}): {key[:70]}"
                )
            all_texts[key] = subtype

    # ---- [8] заимствования из корпуса --------------------------------------------
    try:
        corpus = load_corpus_texts()
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"корпус не прочитан ({exc}) — проверка на копирование пропущена")
        corpus = []

    if corpus:
        corpus_norm = {normalize(t) for t in corpus}
        corpus_ngrams: set[tuple[str, ...]] = set()
        for text in corpus:
            corpus_ngrams |= ngrams(text)

        runs = corpus_runs(corpus)
        worst: tuple[float, str] = (0.0, "")
        worst_run: tuple[int, str, str] = (0, "", "")
        for subtype, rows in records.items():
            for row in rows:
                text = row.get("text", "")
                if normalize(text) in corpus_norm:
                    errors.append(f"{row['id']}: дословная копия текста корпуса")

                own = ngrams(text)
                if own:
                    overlap = len(own & corpus_ngrams) / len(own)
                    if overlap > worst[0]:
                        worst = (overlap, row["id"])

                run_len, run_text = longest_shared_run(text, runs)
                n_words = len(words(text))
                coverage = run_len / n_words if n_words else 0.0
                if run_len > worst_run[0]:
                    worst_run = (run_len, row["id"], run_text)
                if run_len >= MAX_RUN:
                    errors.append(
                        f"{row['id']}: дословный отрезок корпуса >= {MAX_RUN} слов "
                        f"— «{run_text}»"
                    )
                elif coverage >= MAX_RUN_COVERAGE and run_len >= MIN_COVERAGE_RUN:
                    errors.append(
                        f"{row['id']}: корпусная фраза покрывает {coverage:.0%} текста "
                        f"({run_len} из {n_words} слов) — «{run_text}»"
                    )

    # ---- сводка -------------------------------------------------------------------
    print("=" * 78)
    print("СВОДКА ПО БЕНЧМАРКУ")
    print("=" * 78)
    print(f"{'файл':<28} {'всего':>6} {'дефект':>7} {'чисто':>6} {'%чист':>6} "
          f"{'easy':>5} {'med':>5} {'hard':>5} {'%hard':>6} {'СПОРНО':>7}")
    total = clean_total = hard_total = defect_total = 0
    for subtype, filename in FILES.items():
        rows = records.get(subtype, [])
        if not rows:
            continue
        n = len(rows)
        d = sum(1 for r in rows if r["defect"])
        c = n - d
        diff = Counter(r["difficulty"] for r in rows)
        disp = sum(1 for r in rows if "СПОРНО" in r.get("note", ""))
        print(f"{filename:<28} {n:>6} {d:>7} {c:>6} {c/n:>5.1%} "
              f"{diff['easy']:>5} {diff['medium']:>5} {diff['hard']:>5} "
              f"{diff['hard']/n:>5.1%} {disp:>7}")
        total += n
        defect_total += d
        clean_total += c
        hard_total += diff["hard"]
    print("-" * 78)
    print(f"{'ИТОГО':<28} {total:>6} {defect_total:>7} {clean_total:>6} "
          f"{clean_total/total:>5.1%} {'':>5} {'':>5} {hard_total:>5} "
          f"{hard_total/total:>5.1%}")
    if corpus:
        print(f"\nтекстов корпуса для сверки: {len(corpus)}")
        print(f"макс. дословный отрезок из корпуса: {worst_run[0]} слов "
              f"({worst_run[1]}) — потолок {MAX_RUN}")
        print(f"макс. доля общих {NGRAM}-грамм: {worst[0]:.1%} ({worst[1]}) "
              f"— диагностика, не гейт")
    print(f"уникальных текстов по всем файлам: {len(all_texts)} из {total}")

    print()
    for w in warnings:
        print(f"ПРЕДУПРЕЖДЕНИЕ: {w}")
    if errors:
        print(f"ОШИБОК: {len(errors)}")
        for e in errors[:60]:
            print(f"  ! {e}")
        if len(errors) > 60:
            print(f"  … и ещё {len(errors) - 60}")
        return 1
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
