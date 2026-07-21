"""Field addressing and offset arithmetic for anchors — pure functions, no I/O.

An anchor is the one piece of the contract that carries POSITIONAL information across
the engine boundary, and positional information is the kind that goes wrong quietly: an
off-by-one is a highlight one character wide of the truth, which no reviewer notices in
a demo and every user notices in production. This module is therefore deliberately
dependency-free apart from `contracts`, so it can be unit tested to death.

The path grammar, exactly as pinned in the contract:

    complaints_text                 a scalar field (text/textarea/date/select)
    allergies[0]                    item 0 of a list field
    medications_list[1].dose        row 1, column "dose" of a table field

Three states are distinguished on purpose, and collapsing any two of them would lose
information the UI needs:

  * a resolved string, possibly EMPTY — the cell exists and is blank ("не указана
    дозировка" is a real finding about a real cell);
  * `None` — the path is well formed but addresses nothing, because the user deleted the
    row the anchor referred to and the report has not caught up. That is an ordinary
    state of the world, not an error;
  * `AnchorPathError` — the path itself is malformed, which is a bug in the engine that
    produced it and must be loud.

Offsets are measured in CHARACTERS, never bytes. Every payload here is Cyrillic, which
is two bytes per character in UTF-8: a byte-based implementation would place `start` at
roughly twice its correct value and put every highlight in the app in the wrong place.
"""

from __future__ import annotations

import re
from typing import Any, Iterator, Mapping, Sequence

from protocol_quality.contracts import Anchor

#: The whole path grammar in one expression.
#:
#: The index is `-?\d+` rather than `\d+` so that `allergies[-1]` parses as a
#: well-formed path addressing nothing, instead of a syntax error. Python's negative
#: indexing would otherwise silently resolve it to the LAST row: an anchor is a document
#: coordinate, not a Python slice.
_PATH_RE = re.compile(
    r"""
    ^
    (?P<field>[^.\[\]]+)                # field id: no dots, no brackets
    (?: \[ (?P<index>-?\d+) \] )?       # optional row / item index
    (?: \. (?P<column>[^.\[\]]+) )?     # optional table column
    $
    """,
    re.VERBOSE,
)


class AnchorPathError(ValueError):
    """A field path does not parse.

    Raised for syntax errors only. "Points at a row that no longer exists" is not a
    syntax error and yields `None` instead — an anchor routinely outlives the text it
    described.
    """


def parse_path(path: str) -> tuple[str, int | None, str | None]:
    """Split a field path into `(field_id, index, column)`.

    Raises `AnchorPathError` if the path is malformed. A column without an index —
    `medications_list.drug` — is malformed rather than merely absent: addressing a table
    column without saying which row is meaningless.
    """
    match = _PATH_RE.match(path)
    if match is None:
        raise AnchorPathError(f"Некорректный путь к полю: {path!r}")

    field_id = match.group("field")
    raw_index = match.group("index")
    column = match.group("column")

    if column is not None and raw_index is None:
        raise AnchorPathError(
            f"Некорректный путь к полю: {path!r} — колонка таблицы указана без индекса "
            f"строки."
        )

    return field_id, (None if raw_index is None else int(raw_index)), column


def resolve_path(values: Mapping[str, Any], path: str) -> str | None:
    """Resolve a field path against a protocol's `values` to the string it addresses.

    Returns the string (which may be empty), or `None` when the path is well formed but
    addresses nothing: no such field, an index past the end of a list, a column absent
    from a row, or a value that is not text at all.
    """
    field_id, index, column = parse_path(path)

    if field_id not in values:
        return None
    value = values[field_id]

    if index is None:
        # A bare field id addresses a scalar. Pointing it at a list or table field is
        # not a syntax error, but there is no single string there to anchor into.
        return value if isinstance(value, str) else None

    if not isinstance(value, Sequence) or isinstance(value, str):
        return None
    if index < 0 or index >= len(value):
        return None
    item = value[index]

    if column is None:
        return item if isinstance(item, str) else None

    if not isinstance(item, Mapping):
        return None
    cell = item.get(column)
    return cell if isinstance(cell, str) else None


def iter_text_fields(
    values: Mapping[str, Any], form_schema: Mapping[str, Any]
) -> Iterator[tuple[str, str]]:
    """Yield `(path, text)` for every addressable string in a protocol, in schema order.

    Walks the FORM SCHEMA rather than the values dict so the order is the order the
    doctor sees on screen, and so a stray key in `values` that no longer corresponds to a
    field is not offered to a check as if it were part of the document.

    Values absent from `values` are skipped: "never filled in" has no text to point at.
    """
    for section in form_schema.get("sections") or ():
        for field in section.get("fields") or ():
            field_id = field.get("id")
            if not field_id or field_id not in values:
                continue

            field_type = field.get("type")
            value = values[field_id]

            if field_type in ("text", "textarea", "date", "select"):
                if isinstance(value, str):
                    yield field_id, value

            elif field_type == "list":
                if isinstance(value, Sequence) and not isinstance(value, str):
                    for index, item in enumerate(value):
                        if isinstance(item, str):
                            yield f"{field_id}[{index}]", item

            elif field_type == "table":
                if not isinstance(value, Sequence) or isinstance(value, str):
                    continue
                column_ids = [
                    column.get("id")
                    for column in (field.get("columns") or ())
                    if column.get("id")
                ]
                for index, row in enumerate(value):
                    if not isinstance(row, Mapping):
                        continue
                    for column_id in column_ids:
                        cell = row.get(column_id)
                        if isinstance(cell, str):
                            yield f"{field_id}[{index}].{column_id}", cell


def make_anchor(values: Mapping[str, Any], path: str, needle: str) -> Anchor | None:
    """Build an anchor pointing at the FIRST occurrence of `needle` in the addressed value.

    Offsets are computed against the real string, so `value[start:end] == quote` holds by
    construction rather than by the caller's arithmetic — which is the whole reason this
    is a function and not a dataclass literal at each call site.

    Returns `None` when the value does not exist or does not contain `needle`. An engine
    that cannot find its own quote must emit the defect with `anchor: null`, never an
    anchor pointing at offset 0: a wrong highlight is worse than no highlight.

    A malformed path is NOT swallowed here — it propagates as `AnchorPathError`, because
    it means the calling check built a path wrong and that must be fixed, not tolerated.
    """
    if not needle:
        return None

    text = resolve_path(values, path)
    if text is None:
        return None

    start = text.find(needle)
    if start < 0:
        return None

    return Anchor(field_id=path, start=start, end=start + len(needle), quote=needle)


def verify_anchor(values: Mapping[str, Any], anchor: Anchor) -> bool:
    """Do the anchor's offsets still yield its quote in the current text?

    `False` means the text moved under the anchor — the user typed above it, deleted the
    row, or rewrote the sentence. That is what lets a consumer fall back to searching for
    `quote` instead of painting a highlight over the wrong words.

    Never raises. Verification runs while rendering a report, and a malformed path there
    is a "cannot verify", not a crash that takes the whole report down with it.
    """
    try:
        text = resolve_path(values, anchor.field_id)
    except AnchorPathError:
        return False

    if text is None:
        return False

    # Python slicing clamps out-of-range indices silently, so `text[90:99]` on a
    # three-character string is `""` and a naive implementation would happily report
    # that a nonsense anchor with an empty quote verifies. Bounds are checked first.
    if anchor.start < 0 or anchor.end <= anchor.start or anchor.end > len(text):
        return False

    return text[anchor.start : anchor.end] == anchor.quote


def find_anchor(values: Mapping[str, Any], anchor: Anchor) -> Anchor | None:
    """Re-locate a stale anchor by searching for its quote, or `None` if it is gone.

    The server-side twin of the UI's fallback: trust the offsets, and only if they no
    longer hold, look for the text itself. Returns the anchor unchanged when it still
    verifies, a re-offset copy when the quote moved, and `None` when the quote has been
    edited away — in which case the defect is shown without a highlight.
    """
    if verify_anchor(values, anchor):
        return anchor
    try:
        return make_anchor(values, anchor.field_id, anchor.quote)
    except AnchorPathError:
        return None


__all__ = [
    "AnchorPathError",
    "find_anchor",
    "iter_text_fields",
    "make_anchor",
    "parse_path",
    "resolve_path",
    "verify_anchor",
]
