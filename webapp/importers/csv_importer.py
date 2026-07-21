"""Importer for `.csv` uploads.

Two layouts are accepted, because both are what people hand you when you ask for "the
protocol as a table":

  KEY/VALUE — two columns, one field per row:

      Жалобы пациента;Головная боль в затылочной области...
      Код МКБ-10;I10

  HEADER + ROW — field names across the top, one protocol underneath:

      Жалобы пациента;Код МКБ-10
      Головная боль...;I10

Choosing between them is `grid.items_from_grid`'s job, shared with the `.xlsx` importer so
the two cannot drift apart on the same spreadsheet.

What is genuinely CSV's own problem, and all this module still owns, is getting bytes to
a grid at all: encoding and delimiter are both sniffed. Russian Excel writes `;` as the
separator and frequently Windows-1251 as the encoding, and a demo that only reads
comma-separated UTF-8 will fail on the first file a Russian user exports.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Mapping, Sequence

from webapp.importers import ParseResult, collect_values
from webapp.importers.grid import items_from_grid


def _decode(raw: bytes) -> tuple[str, list[str]]:
    """Decode CSV bytes, trying UTF-8 (with or without BOM) then Windows-1251."""
    try:
        return raw.decode("utf-8-sig"), []
    except UnicodeDecodeError:
        pass
    try:
        return raw.decode("cp1251"), ["Файл прочитан в кодировке Windows-1251."]
    except UnicodeDecodeError:
        return (
            raw.decode("utf-8", errors="replace"),
            ["Файл содержит некорректные символы, часть текста могла быть повреждена."],
        )


def _delimiter(text: str) -> str:
    """Pick the separator.

    `csv.Sniffer` is tried first and trusted when it succeeds; it reads quoting rules
    that a character count cannot. When it fails — short files, a single column — we
    count `;` against `,` in the first few lines, which is the distinction that actually
    matters here since Russian Excel emits `;`.
    """
    sample = "\n".join(text.splitlines()[:20])
    try:
        return csv.Sniffer().sniff(sample, delimiters=";,\t").delimiter
    except csv.Error:
        pass
    if sample.count(";") > sample.count(","):
        return ";"
    if sample.count("\t") > sample.count(","):
        return "\t"
    return ","


def _rows(text: str, delimiter: str) -> list[list[str]]:
    """Read into rows, dropping rows that are entirely empty."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows: list[list[str]] = []
    for row in reader:
        cells = [cell.strip() for cell in row]
        if any(cells):
            rows.append(cells)
    return rows


def parse(
    raw: bytes, filename: str, form_schema: Mapping[str, Any]
) -> ParseResult:
    """Parse a CSV upload into form values plus user-facing warnings."""
    text, warnings = _decode(raw)
    if not text.strip():
        warnings.append("Файл пуст.")
        return {}, warnings

    rows = _rows(text, _delimiter(text))
    if not rows:
        warnings.append("В файле нет ни одной заполненной строки.")
        return {}, warnings

    items, _ = items_from_grid(rows, form_schema)

    values, more = collect_values(items, form_schema)
    warnings.extend(more)
    if not values:
        warnings.append("Ни один столбец не совпал с полем протокола.")
    return values, warnings


__all__ = ["parse"]
