"""Жёсткая валидация бенчмарка детекции сокращений.

    uv run python datasets/benchmarks/abbreviations/validate.py

Проверяет ВСЁ, что заявлено в SCHEMA.md, плюс добросовестность:
независимость файлов друг от друга и от корпуса заказчика.
Выход 0 — всё сошлось; 1 — есть нарушения (печатаются построчно).
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FILES = ["medical_gastro.jsonl", "medical_other.jsonl", "nonmedical.jsonl", "adversarial.jsonl"]
XLSX = ROOT / "data" / "dataset" / "dataset.xlsx"

KINDS = {
    "truncation",
    "initialism",
    "slash",
    "hyphen",
    "latin",
    "compound",
    "unit",
    "contraction",
}
DIFFICULTIES = {"easy", "medium", "hard"}
REQUIRED = {"id", "domain", "section", "text", "abbreviations", "difficulty", "note"}
CLEAN_FLOOR = 0.35

_WS = re.compile(r"\s+")


def norm(s: str) -> str:
    """Нормализация для сравнения текстов: NFKC, схлопнутые пробелы, нижний регистр."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", s)).strip().lower()


def load(path: Path) -> list[tuple[int, dict]]:
    """Строки файла как (номер строки, объект). Битый JSON — фатально сразу."""
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append((i, json.loads(line)))
        except json.JSONDecodeError as exc:
            print(f"ФАТАЛЬНО {path.name}:{i} невалидный JSON: {exc}")
            raise SystemExit(1)
    return out


def check_file(path: Path, errs: list[str]) -> list[dict]:
    """Все внутрифайловые инварианты. Возвращает записи для сквозных проверок."""
    rows = load(path)
    name = path.name
    seen_ids: dict[str, int] = {}
    seen_texts: dict[str, int] = {}
    clean = 0

    for ln, o in rows:
        where = f"{name}:{ln}"

        missing = REQUIRED - o.keys()
        if missing:
            errs.append(f"{where} нет полей: {sorted(missing)}")
            continue

        oid = o["id"]
        if oid in seen_ids:
            errs.append(f"{where} дубль id {oid!r} (уже на строке {seen_ids[oid]})")
        seen_ids[oid] = ln

        text = o["text"]
        key = norm(text)
        if key in seen_texts:
            errs.append(f"{where} дубль text (уже на строке {seen_texts[key]})")
        seen_texts[key] = ln

        if o["difficulty"] not in DIFFICULTIES:
            errs.append(f"{where} difficulty={o['difficulty']!r} вне {sorted(DIFFICULTIES)}")

        abbrs = o["abbreviations"]
        if not abbrs:
            clean += 1

        spans: list[tuple[int, int, str]] = []
        for a in abbrs:
            if not {"span", "surface", "kind"} <= a.keys():
                errs.append(f"{where} {oid} у аннотации нет span/surface/kind: {a}")
                continue
            s, e = a["span"]
            surf = a["surface"]
            if not (0 <= s < e <= len(text)):
                errs.append(f"{where} {oid} span {(s, e)} вне текста длиной {len(text)}")
                continue
            if text[s:e] != surf:
                errs.append(
                    f"{where} {oid} span {(s, e)} даёт {text[s:e]!r}, а surface={surf!r}"
                )
            if a["kind"] not in KINDS:
                errs.append(f"{where} {oid} kind={a['kind']!r} вне словаря")
            spans.append((s, e, surf))

        spans.sort()
        for (s1, e1, t1), (s2, e2, t2) in zip(spans, spans[1:]):
            if s2 < e1:
                errs.append(
                    f"{where} {oid} пересечение спанов {t1!r}{(s1, e1)} и {t2!r}{(s2, e2)}"
                )

    share = clean / len(rows) if rows else 0.0
    if share < CLEAN_FLOOR:
        errs.append(
            f"{name}: чистых текстов {clean}/{len(rows)} = {share:.1%}, "
            f"порог {CLEAN_FLOOR:.0%} НЕ выполнен"
        )
    return [o for _, o in rows]


def cross_file(all_rows: dict[str, list[dict]], errs: list[str]) -> None:
    """Один и тот же текст в двух файлах убивает независимость срезов."""
    owner: dict[str, tuple[str, str]] = {}
    for fname, rows in all_rows.items():
        for o in rows:
            key = norm(o["text"])
            if key in owner and owner[key][0] != fname:
                prev_f, prev_id = owner[key]
                errs.append(
                    f"МЕЖФАЙЛОВЫЙ ДУБЛЬ: {fname}/{o['id']} == {prev_f}/{prev_id}: {o['text'][:60]!r}"
                )
            owner.setdefault(key, (fname, o["id"]))


def customer_corpus() -> set[str]:
    """Нормализованные строки всех текстовых колонок корпуса заказчика."""
    if not XLSX.exists():
        print(f"ВНИМАНИЕ: {XLSX} не найден — проверка на копирование ПРОПУЩЕНА")
        return set()
    try:
        import openpyxl
    except ImportError:
        print("ВНИМАНИЕ: openpyxl не установлен — проверка на копирование ПРОПУЩЕНА")
        return set()

    wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
    cells: set[str] = set()
    for ws in wb.worksheets:
        for row in ws.iter_rows(values_only=True):
            for v in row:
                if isinstance(v, str) and v.strip():
                    cells.add(norm(v))
    wb.close()
    return cells


def plagiarism(all_rows: dict[str, list[dict]], corpus: set[str], errs: list[str]) -> None:
    """Точное совпадение нормализованной строки с ячейкой корпуса заказчика."""
    if not corpus:
        return
    for fname, rows in all_rows.items():
        for o in rows:
            if norm(o["text"]) in corpus:
                errs.append(f"КОПИЯ ИЗ КОРПУСА: {fname}/{o['id']}: {o['text'][:70]!r}")


def summary(all_rows: dict[str, list[dict]]) -> None:
    kinds: Counter[str] = Counter()
    diffs: Counter[str] = Counter()
    per_file = []
    total_ann = 0
    total_clean = 0

    for fname in FILES:
        rows = all_rows[fname]
        clean = sum(1 for o in rows if not o["abbreviations"])
        ann = sum(len(o["abbreviations"]) for o in rows)
        fk: Counter[str] = Counter()
        for o in rows:
            diffs[o["difficulty"]] += 1
            for a in o["abbreviations"]:
                kinds[a["kind"]] += 1
                fk[a["kind"]] += 1
        per_file.append((fname, len(rows), ann, clean, clean / len(rows)))
        total_ann += ann
        total_clean += clean

    n = sum(len(r) for r in all_rows.values())
    print("\n" + "=" * 78)
    print("СВОДКА ПО БЕНЧМАРКУ")
    print("=" * 78)
    print(f"{'файл':<26}{'примеров':>10}{'аннотаций':>11}{'чистых':>9}{'доля':>9}")
    for fname, cnt, ann, clean, share in per_file:
        print(f"{fname:<26}{cnt:>10}{ann:>11}{clean:>9}{share:>8.1%}")
    print(f"{'ИТОГО':<26}{n:>10}{total_ann:>11}{total_clean:>9}{total_clean / n:>8.1%}")

    print("\nпо kind:")
    for k, v in kinds.most_common():
        print(f"  {k:<14}{v:>5}")
    print("\nпо difficulty:")
    for d in ("easy", "medium", "hard"):
        print(f"  {d:<14}{diffs[d]:>5}")

    sect: Counter[str] = Counter()
    for rows in all_rows.values():
        for o in rows:
            sect[o.get("section") or "—"] += 1
    print("\nпо section (топ-12):")
    for s, v in sect.most_common(12):
        print(f"  {s:<26}{v:>5}")


def main() -> int:
    errs: list[str] = []
    all_rows: dict[str, list[dict]] = {}

    for fname in FILES:
        path = HERE / fname
        if not path.exists():
            errs.append(f"НЕТ ФАЙЛА {path}")
            continue
        all_rows[fname] = check_file(path, errs)

    cross_file(all_rows, errs)
    plagiarism(all_rows, customer_corpus(), errs)

    print("=" * 78)
    print("ВАЛИДАЦИЯ")
    print("=" * 78)
    if errs:
        print(f"НАРУШЕНИЙ: {len(errs)}\n")
        for e in errs:
            print("  " + e)
    else:
        print("нарушений нет")

    summary(all_rows)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
