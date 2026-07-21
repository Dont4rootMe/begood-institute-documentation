"""Reading a two-dimensional grid of cells as protocol fields.

Shared by every tabular importer — `.csv` today, `.xlsx` alongside it, whatever ships
next. A format module's job ends at "here are the rows as lists of cells"; everything
about what a grid MEANS lives here, so CSV and Excel cannot drift apart in how they read
the same spreadsheet.

Two layouts are accepted, because both are what people hand you when you ask for "the
protocol as a table":

  KEY/VALUE — two columns, one field per row:

      Жалобы пациента | Головная боль в затылочной области...
      Код МКБ-10      | I10

  HEADER + ROW — field names across the top, one protocol underneath:

      Жалобы пациента | Код МКБ-10
      Головная боль...| I10

They are genuinely ambiguous — a two-field header+row sheet is also a 2x2 key/value grid
— so the layout is NOT guessed from the shape. Both readings are SCORED by how many form
fields each actually resolves, and the better one wins. That is decidable, deterministic,
and degrades sensibly on a file that is neither.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from webapp.importers import build_field_lookup, resolve_field

Row = Sequence[str]


def key_value_items(rows: Sequence[Row]) -> list[tuple[str, Any]]:
    """Read the grid as one field per row: first cell is the key, the rest is the value.

    Cells beyond the second are joined with newlines rather than dropped, so a row that
    spilled into extra columns (a list field exported across cells) survives.
    """
    items: list[tuple[str, Any]] = []
    for row in rows:
        if not row or not str(row[0]).strip():
            continue
        rest = [cell for cell in row[1:] if cell]
        items.append((row[0], "\n".join(rest)))
    return items


def header_items(rows: Sequence[Row]) -> list[tuple[str, Any]]:
    """Read the grid as a header row followed by data rows.

    Multiple data rows are collapsed by joining each column with newlines: a sheet
    holding several medication rows is a real export, and keeping the text lets
    `coerce_value` turn it into list or table rows downstream.
    """
    if len(rows) < 2:
        return []
    header = rows[0]
    items: list[tuple[str, Any]] = []
    for index, name in enumerate(header):
        if not str(name).strip():
            continue
        column = [row[index] for row in rows[1:] if index < len(row) and row[index]]
        items.append((name, "\n".join(column)))
    return items


def score(items: Sequence[tuple[str, Any]], lookup: Mapping[str, dict[str, Any]]) -> int:
    """How many of these keys are real form fields — the tie-breaker between layouts."""
    return sum(1 for key, _ in items if resolve_field(key, lookup) is not None)


def items_from_grid(
    rows: Sequence[Row], form_schema: Mapping[str, Any]
) -> tuple[list[tuple[str, Any]], int]:
    """Choose the better reading of a grid and return its (key, value) pairs.

    Also returns the score, so a caller holding several candidate grids — the sheets of a
    workbook — can pick between them on the same measure.

    Ties go to key/value: it is the layout that survives a file with one recognised
    field, and it never silently swallows a data row as a header.
    """
    lookup = build_field_lookup(form_schema)
    pairs = key_value_items(rows)
    across = header_items(rows)

    pairs_score = score(pairs, lookup)
    across_score = score(across, lookup)
    if across_score > pairs_score:
        return across, across_score
    return pairs, pairs_score


__all__ = ["header_items", "items_from_grid", "key_value_items", "score"]
