"""Registry of upload parsers, keyed by file extension.

Adding a format later — .docx, .xlsx, an HL7 export — means writing one module with a
`parse` function and adding one line to `_REGISTRY`. No route changes, no UI changes,
no `if filename.endswith(...)` chain anywhere else in the codebase. The HTTP layer asks
this package what it supports and hands it bytes.

THE CONTRACT EVERY IMPORTER HONOURS:

    parse(raw: bytes, filename: str, form_schema: Mapping) -> tuple[values, warnings]

and, critically, an importer NEVER RAISES on unrecognised content. A partial parse that
lands the specialist in the form with six of nine fields filled is strictly better than
an error page that makes them start over — they can see what arrived and fix the rest.
Everything the parser could not make sense of comes back as a Russian `warnings` string
instead of an exception. The only failure this package signals is `UnsupportedFileType`,
raised before parsing when nothing can handle the extension at all.

Reporting is as far as this package goes. A parse that salvaged NOTHING is still a
successful return of `({}, warnings)`; it is the HTTP layer that decides such an upload
is worth refusing, because only it knows that the alternative is creating an empty
protocol the user would mistake for a successful import.

This module also owns the two pieces of knowledge every importer needs and none should
re-implement: how to resolve an arbitrary incoming key (a field id, or a human label
typed into a spreadsheet) onto a form field, and how to coerce a loose value into the
shape that field's type requires.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Protocol, Sequence

FieldValue = str | list[str] | list[dict[str, str]]

#: (values, warnings) — warnings are user-facing Russian text.
ParseResult = tuple[dict[str, FieldValue], list[str]]

#: Field types whose value is a single string.
_SCALAR_TYPES = frozenset({"text", "textarea", "date", "select"})


class UnsupportedFileType(Exception):
    """No importer is registered for this file's extension."""

    def __init__(self, extension: str) -> None:
        super().__init__(f"unsupported file extension: {extension!r}")
        self.extension = extension


class ImporterFn(Protocol):
    """Callable signature every registered parser satisfies."""

    def __call__(
        self, raw: bytes, filename: str, form_schema: Mapping[str, Any]
    ) -> ParseResult: ...


# --- Key resolution -----------------------------------------------------------


def _normalise_key(key: str) -> str:
    """Fold an incoming key to a comparable form.

    Case, surrounding punctuation and internal whitespace runs are all noise from a
    spreadsheet round-trip. `ё` is folded to `е` because Russian keyboards and Russian
    exports disagree about it constantly, and "Дата приема" failing to match "Дата
    приёма" would be an infuriating way to lose a column.
    """
    folded = key.strip().strip(":*").casefold().replace("ё", "е")
    return re.sub(r"\s+", " ", folded)


def iter_fields(form_schema: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flatten the schema's sections into a single list of field definitions."""
    fields: list[dict[str, Any]] = []
    for section in form_schema.get("sections") or ():
        if not isinstance(section, Mapping):
            continue
        for field in section.get("fields") or ():
            if isinstance(field, Mapping) and isinstance(field.get("id"), str):
                fields.append(dict(field))
    return fields


def build_field_lookup(form_schema: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Map every accepted spelling of a field onto its definition.

    Both the machine id (`complaints_text`) and the human label ("Жалобы пациента") are
    registered, because a JSON export uses ids and a hand-made spreadsheet uses labels,
    and both are legitimate things to drop on this app.
    """
    lookup: dict[str, dict[str, Any]] = {}
    for field in iter_fields(form_schema):
        lookup[_normalise_key(field["id"])] = field
        label = field.get("label")
        if isinstance(label, str) and label.strip():
            # `setdefault`: an id always wins over a label that happens to collide.
            lookup.setdefault(_normalise_key(label), field)
    return lookup


def resolve_field(
    key: str, lookup: Mapping[str, dict[str, Any]]
) -> dict[str, Any] | None:
    """Find the field an incoming key refers to, or None if it is unknown."""
    return lookup.get(_normalise_key(key))


# --- Value coercion -----------------------------------------------------------


def _as_text(value: Any) -> str:
    """Flatten anything into a single string without losing what was written."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, Mapping):
        return "; ".join(f"{k}: {_as_text(v)}" for k, v in value.items() if _as_text(v))
    if isinstance(value, Sequence):
        return "\n".join(_as_text(item) for item in value)
    return str(value)


def _split_lines(text: str) -> list[str]:
    """Split a blob into list items.

    Newlines first, and only if there are none does `;` count as a separator — a single
    free-text allergy entry may legitimately contain a semicolon, so treating it as a
    separator whenever a newline is available would shred real content.
    """
    parts = [p.strip() for p in text.splitlines()]
    if len([p for p in parts if p]) <= 1 and ";" in text:
        parts = [p.strip() for p in text.split(";")]
    return [p for p in parts if p]


def _option_value(field_or_column: Mapping[str, Any], raw: str) -> tuple[str, bool]:
    """Map a select value onto a legal option, accepting either value or label.

    A spreadsheet holds "Терапевт", the form stores "therapist". Returning the label
    unchanged would leave the select rendering as empty, so the label is translated.
    The bool is False when nothing matched, which the caller turns into a warning.
    """
    options = field_or_column.get("options")
    if not isinstance(options, Sequence):
        return raw, True
    wanted = _normalise_key(raw)
    for option in options:
        if not isinstance(option, Mapping):
            continue
        if _normalise_key(str(option.get("value", ""))) == wanted:
            return str(option["value"]), True
    for option in options:
        if not isinstance(option, Mapping):
            continue
        if _normalise_key(str(option.get("label", ""))) == wanted:
            return str(option["value"]), True
    return raw, False


def _coerce_table(
    field: Mapping[str, Any], value: Any, warnings: list[str]
) -> list[dict[str, str]]:
    """Coerce anything into table rows, keeping only columns the table declares."""
    columns = [c for c in (field.get("columns") or ()) if isinstance(c, Mapping)]
    if not columns:
        return []
    column_lookup = {_normalise_key(str(c["id"])): c for c in columns}
    for column in columns:
        label = column.get("label")
        if isinstance(label, str):
            column_lookup.setdefault(_normalise_key(label), column)
    first_column_id = str(columns[0]["id"])
    label = field.get("label") or field.get("id")

    rows_in: list[Any]
    if isinstance(value, str):
        rows_in = list(_split_lines(value))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        rows_in = list(value)
    elif value is None:
        rows_in = []
    else:
        rows_in = [value]

    unknown_keys: set[str] = set()
    rows_out: list[dict[str, str]] = []
    for row in rows_in:
        if isinstance(row, Mapping):
            out: dict[str, str] = {}
            for key, cell in row.items():
                column = column_lookup.get(_normalise_key(str(key)))
                if column is None:
                    unknown_keys.add(str(key))
                    continue
                text = _as_text(cell)
                if column.get("type") == "select" and text:
                    text, matched = _option_value(column, text)
                    if not matched:
                        warnings.append(
                            f"«{label}»: значение «{text}» не входит в список допустимых "
                            f"для столбца «{column.get('label', column['id'])}»."
                        )
                out[str(column["id"])] = text
            if any(out.values()):
                rows_out.append(out)
        else:
            # A flat value where a row was expected: keep the text in the first column
            # rather than discarding it. The specialist can see it and move it.
            text = _as_text(row).strip()
            if text:
                rows_out.append({first_column_id: text})
    if unknown_keys:
        warnings.append(
            f"«{label}»: столбцы не распознаны и пропущены: "
            + ", ".join(sorted(unknown_keys))
            + "."
        )
    return rows_out


def coerce_value(
    field: Mapping[str, Any], value: Any, warnings: list[str]
) -> FieldValue:
    """Force a loose incoming value into the shape this field's type requires.

    Everything is a string at the leaves — the form is free-text medical documentation
    and coercing a dose to a number would lose what the doctor actually wrote.
    """
    field_type = str(field.get("type", "text"))
    label = field.get("label") or field.get("id")

    if field_type == "table":
        return _coerce_table(field, value, warnings)

    if field_type == "list":
        if isinstance(value, str):
            return _split_lines(value)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return [text for text in (_as_text(item).strip() for item in value) if text]
        text = _as_text(value).strip()
        return [text] if text else []

    if field_type in _SCALAR_TYPES:
        text = _as_text(value).strip()
        if field_type == "select" and text:
            text, matched = _option_value(field, text)
            if not matched:
                warnings.append(
                    f"«{label}»: значение «{text}» не входит в список допустимых."
                )
        return text

    # Unknown type in a schema this app itself ships: keep the text, say so once.
    warnings.append(f"«{label}»: неизвестный тип поля «{field_type}», сохранено как текст.")
    return _as_text(value)


def collect_values(
    items: Sequence[tuple[str, Any]],
    form_schema: Mapping[str, Any],
) -> ParseResult:
    """Turn (key, value) pairs from any source into form values plus warnings.

    Shared by every importer so that "unknown key" and "wrong shape" behave identically
    whether the upload was JSON or CSV.
    """
    lookup = build_field_lookup(form_schema)
    values: dict[str, FieldValue] = {}
    warnings: list[str] = []
    unknown: list[str] = []

    for key, raw_value in items:
        field = resolve_field(key, lookup)
        if field is None:
            unknown.append(str(key))
            continue
        values[str(field["id"])] = coerce_value(field, raw_value, warnings)

    if unknown:
        warnings.append(
            "Неизвестные поля пропущены: " + ", ".join(unknown[:20])
            + (" и др." if len(unknown) > 20 else "")
            + "."
        )
    return values, warnings


# --- Registry -----------------------------------------------------------------


def _load_registry() -> dict[str, ImporterFn]:
    # Imported lazily inside the function to keep the module import graph acyclic:
    # the format modules import the helpers above.
    from webapp.importers import csv_importer, json_importer, xlsx_importer

    return {
        ".json": json_importer.parse,
        ".csv": csv_importer.parse,
        ".xlsx": xlsx_importer.parse,
    }


_REGISTRY: dict[str, ImporterFn] | None = None


def _registry() -> dict[str, ImporterFn]:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = _load_registry()
    return _REGISTRY


def _extension(filename: str) -> str:
    _, dot, ext = filename.rpartition(".")
    return f".{ext.lower()}" if dot else ""


def supported_extensions() -> tuple[str, ...]:
    """Extensions this build can import, for error messages and for the file picker."""
    return tuple(sorted(_registry()))


def importer_for(filename: str) -> ImporterFn | None:
    """The parser for this filename, or None when the extension is not supported."""
    return _registry().get(_extension(filename))


def parse_upload(
    raw: bytes, filename: str, form_schema: Mapping[str, Any]
) -> ParseResult:
    """Dispatch an upload to its parser.

    Raises `UnsupportedFileType` — and only that — when nothing can read the extension.
    Anything the chosen parser cannot understand comes back as warnings.
    """
    parser: Callable[..., ParseResult] | None = importer_for(filename)
    if parser is None:
        raise UnsupportedFileType(_extension(filename))
    return parser(raw, filename, form_schema)


__all__ = [
    "FieldValue",
    "ImporterFn",
    "ParseResult",
    "UnsupportedFileType",
    "build_field_lookup",
    "coerce_value",
    "collect_values",
    "importer_for",
    "iter_fields",
    "parse_upload",
    "resolve_field",
    "supported_extensions",
]
