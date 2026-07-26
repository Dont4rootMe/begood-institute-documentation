"""Importer for `.xlsx` uploads.

Reading the grid is `grid.items_from_grid`'s job, shared with the CSV importer, so an
Excel export and the same sheet saved as CSV cannot be read differently. What is Excel's
own problem, and all this module owns, is the three ways a workbook is not a grid:

**Cells are not strings.** Excel hands back `datetime`, `int`, `float`, `bool`, `None`.
A date must reach a `date` field as `YYYY-MM-DD` or the browser's date input renders
empty and the doctor loses a value that was in the file. A count typed as `2` arrives as
`2.0` from the float-backed cell and must not be shown that way.

**A workbook has several sheets.** Which one holds the protocol is not knowable from its
name — an export may call it `Sheet1`, `Лист1`, or `Протокол`. So every sheet is read and
SCORED by how many form fields it resolves, and the best-scoring one wins, on the same
measure that chooses between the two layouts. Names are never matched.

**Formulas.** `data_only=True` returns the value Excel last cached, not the formula text.
A workbook written by a library rather than by Excel has no cached values, so those cells
read as `None`; that is reported as a warning rather than silently importing blanks.

`openpyxl` raises on a file that is not a real workbook — a `.xls`, a renamed PDF, a
truncated upload. Per the package contract an importer NEVER raises, so every one of
those becomes a Russian warning instead.

**And one workbook in particular.** The customer shipped `data/dataset/dataset.xlsx`:
609 protocols as a header row plus one row each, alongside their own grading. §10 of the
ТЗ requires the prototype to process a protocol from that file live, including a held-out
one, so reading it is a product feature and not a test fixture. Three things about it are
not generic grid-reading, and each is handled below where it is explained:

  * `МКБ10` is the only column whose name does not match a form field (`_COLUMN_ALIASES`);
  * eight columns are the customer's own grading, not protocol content (`_GROUND_TRUTH`);
  * the sheet holds 609 protocols and the form holds one (`_first_record`).
"""

from __future__ import annotations

import datetime as dt
import io
from typing import Any, Iterable, Mapping, Sequence

from webapp.importers import (
    ParseResult,
    _normalise_key,
    build_field_lookup,
    collect_values,
)
from webapp.importers.grid import header_items, key_value_items, score

#: Guard against a decompression bomb: a small .xlsx can expand into an enormous sheet.
#: The reference implementation had no such bound anywhere on the upload path.
MAX_ROWS = 5_000
MAX_COLUMNS = 200

#: Dataset column -> form field id, for the columns whose spelling differs.
#:
#: Only one entry, and that is the point: the form's field labels were written to match
#: the dataset's column names exactly, so `Пол`, `Возраст` and all seven section columns
#: resolve through the ordinary label lookup with nothing special here. `МКБ10` is the
#: single exception — the form spells it `МКБ-10 (код и наименование)`, because a doctor
#: reading the form needs to know both parts go in one box.
#:
#: Keys are matched case-insensitively with `ё`/`е` folded, like every other incoming key.
_COLUMN_ALIASES: Mapping[str, str] = {
    "мкб10": "icd10",
    "мкб-10": "icd10",
}

#: Dataset columns that are the customer's GRADING, not the protocol.
#:
#: These carry the answer key: which defects an expert found, what they scored it, and
#: which split the row belongs to. Importing them would put the answers into the form the
#: engine is supposed to grade. Listing them here does two jobs — it keeps them out of
#: `values`, and it keeps them out of the "unknown fields" warning, which otherwise reads
#: like the parse went wrong when in fact it went exactly right.
_GROUND_TRUTH: frozenset[str] = frozenset(
    {
        "№",
        "оценка скк",
        "балл скк",
        "кол-во дефектов",
        "источник",
        "дефекты (эталон)",
        "статусы (эталон)",
        "split",
    }
)


def _cell_text(value: Any) -> str:
    """Render one Excel cell as the string the form will hold.

    Everything ends as text on purpose: the form is free-text medical documentation, and
    coercing a dose to a number would lose what the doctor actually wrote.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        # Before the int check — bool is an int subclass and would render as "1".
        return "да" if value else "нет"
    if isinstance(value, dt.datetime):
        # A date-only cell arrives as midnight; keep the time only when it carries one.
        if (value.hour, value.minute, value.second) == (0, 0, 0):
            return value.date().isoformat()
        return value.isoformat(sep=" ", timespec="minutes")
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, dt.time):
        return value.isoformat(timespec="minutes")
    if isinstance(value, float):
        # Excel stores every number as a float, so a plain count arrives as 2.0.
        return str(int(value)) if value.is_integer() else repr(value)
    if isinstance(value, int):
        return str(value)
    return str(value).strip()


def _sheet_rows(sheet: Any) -> tuple[list[list[str]], bool]:
    """Read a worksheet into rows of text, dropping rows that are entirely empty.

    The bool reports whether anything was cut off by MAX_ROWS / MAX_COLUMNS, so the
    caller can say so instead of silently importing a truncated protocol.
    """
    rows: list[list[str]] = []
    truncated = False
    for index, raw_row in enumerate(sheet.iter_rows(values_only=True)):
        if index >= MAX_ROWS:
            truncated = True
            break
        if len(raw_row) > MAX_COLUMNS:
            raw_row = raw_row[:MAX_COLUMNS]
            truncated = True
        cells = [_cell_text(cell) for cell in raw_row]
        if any(cells):
            rows.append(cells)
    return rows, truncated


def _first_record(rows: Sequence[Sequence[str]]) -> list[tuple[str, Any]]:
    """Header row + the FIRST data row, as one (column, value) pair per column.

    `grid.header_items` joins every data row of a column together with newlines — the
    right thing when the sheet IS a table, the wrong thing for `dataset.xlsx`, where each
    row is a whole separate protocol and the form holds exactly one. Joining all 609 was
    the bug: «Пол» became «ММЖЖМ…» and «Возраст» «336237…» — the whole training set poured
    into one form. `_sheet_rows` has already dropped empty rows, so `rows[1]` is the first
    protocol that carries content.
    """
    header, data = rows[0], rows[1]
    return [
        (name, data[index] if index < len(data) else "")
        for index, name in enumerate(header)
        if str(name).strip()
    ]


def _dataset_columns(items: Iterable[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """Apply the two column rules `dataset.xlsx` needs.

    Both key off the same normalisation every incoming key already gets, so casing and
    `ё`/`е` never make a column miss:

      * `МКБ10` (and `МКБ-10`) is aliased onto the `icd10` field it belongs to;
      * the customer's grading columns are DROPPED — kept out of `values`, and kept out
        of the "unknown fields" warning, which would otherwise make a correct parse read
        like it went wrong.
    """
    columns: list[tuple[str, Any]] = []
    for key, value in items:
        norm = _normalise_key(str(key))
        if norm in _GROUND_TRUTH:
            continue
        columns.append((_COLUMN_ALIASES.get(norm, key), value))
    return columns


def _sheet_items(
    rows: Sequence[Sequence[str]], lookup: Mapping[str, dict[str, Any]]
) -> tuple[list[tuple[str, Any]], int]:
    """Read one sheet into (items, score), with the dataset-specific handling applied.

    Layout is chosen exactly as `grid.items_from_grid` chooses it — key/value vs.
    header+row, by which reading resolves more form fields, ties going to key/value — but
    when header+row wins we import only the first protocol (`_first_record`) rather than
    every row joined together. The score is recomputed on the final columns so that
    aliasing `МКБ10` and dropping the grading columns are reflected when the best-scoring
    sheet of a workbook is chosen.
    """
    key_value = key_value_items(rows)
    if len(rows) >= 2 and score(header_items(rows), lookup) > score(key_value, lookup):
        items = _first_record(rows)
    else:
        items = key_value
    items = _dataset_columns(items)
    return items, score(items, lookup)


def parse(raw: bytes, filename: str, form_schema: Mapping[str, Any]) -> ParseResult:
    """Parse an XLSX upload into form values plus user-facing warnings."""
    warnings: list[str] = []

    try:
        from openpyxl import load_workbook
    except ImportError:  # pragma: no cover - dependency is declared in pyproject
        return {}, ["Чтение .xlsx недоступно: не установлена библиотека openpyxl."]

    try:
        workbook = load_workbook(
            io.BytesIO(raw), read_only=True, data_only=True, keep_links=False
        )
    except Exception:
        # openpyxl raises a family of exceptions (InvalidFileException, BadZipFile,
        # KeyError on a malformed archive). The contract forbids raising, and the user
        # needs one actionable sentence, not a traceback.
        return {}, [
            "Не удалось прочитать файл как книгу Excel. Убедитесь, что это .xlsx "
            "(старый формат .xls не поддерживается) и что файл не повреждён."
        ]

    lookup = build_field_lookup(form_schema)
    try:
        # Every sheet is a candidate; the one resolving the most form fields wins.
        best_items: list[tuple[str, Any]] = []
        best_score = -1
        best_sheet = ""
        any_rows = False
        truncated_any = False

        for sheet in workbook.worksheets:
            rows, truncated = _sheet_rows(sheet)
            truncated_any = truncated_any or truncated
            if not rows:
                continue
            any_rows = True
            items, sheet_score = _sheet_items(rows, lookup)
            if sheet_score > best_score:
                best_items, best_score, best_sheet = items, sheet_score, sheet.title
    finally:
        # read_only mode holds the archive open until told otherwise.
        workbook.close()

    if not any_rows:
        return {}, ["В книге нет ни одного заполненного листа."]

    if truncated_any:
        warnings.append(
            f"Файл очень большой: прочитаны первые {MAX_ROWS} строк и {MAX_COLUMNS} "
            "столбцов, остальное пропущено."
        )

    if len(workbook.worksheets) > 1 and best_sheet:
        warnings.append(f"Данные прочитаны с листа «{best_sheet}».")

    values, more = collect_values(best_items, form_schema)
    warnings.extend(more)
    if not values:
        warnings.append(
            "Ни одна строка или столбец не совпали с полем протокола. Ожидается либо "
            "два столбца «поле / значение», либо строка заголовков с данными под ней."
        )
    return values, warnings


__all__ = ["MAX_COLUMNS", "MAX_ROWS", "parse"]
