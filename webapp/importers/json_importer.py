"""Importer for `.json` uploads.

Three shapes are accepted, because all three are things people actually have on disk:

  1. a flat object of field values          {"complaints_text": "...", ...}
  2. a document with a "values" key         {"id": ..., "values": {...}}   <- our own
                                            protocol.json, so exporting and re-importing
                                            round-trips
  3. a single-element array                 [{...}]                        <- what a
                                            "export selected rows" button tends to emit

Anything else — a bare string, a two-element array, malformed JSON — produces an empty
value set and a warning explaining why. It never raises: a partial parse is the point,
and a stack trace helps nobody. Whether an empty result is worth refusing the upload
over is the HTTP layer's decision, not this module's; here it is simply reported.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from webapp.importers import ParseResult, collect_values


def _decode(raw: bytes) -> tuple[str, list[str]]:
    """Decode bytes to text, tolerating a BOM and, failing that, mojibake.

    `utf-8-sig` strips the byte-order mark Windows editors prepend. The lossy fallback
    exists so that one bad byte in an otherwise fine file does not cost the user the
    whole import — they will see the damage in the form and can fix that one field.
    """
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


def _unwrap(payload: Any, warnings: list[str]) -> Mapping[str, Any] | None:
    """Reduce any of the accepted shapes to a flat mapping of field values."""
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        items = list(payload)
        if not items:
            warnings.append("Файл содержит пустой список — заполнять нечего.")
            return None
        if len(items) > 1:
            warnings.append(
                f"В файле {len(items)} записей; импортирована только первая."
            )
        payload = items[0]

    if not isinstance(payload, Mapping):
        warnings.append("Ожидался объект с полями протокола — файл имеет другую структуру.")
        return None

    nested = payload.get("values")
    if isinstance(nested, Mapping):
        return nested
    return payload


def parse(
    raw: bytes, filename: str, form_schema: Mapping[str, Any]
) -> ParseResult:
    """Parse a JSON upload into form values plus user-facing warnings."""
    text, warnings = _decode(raw)
    try:
        payload = json.loads(text) if text.strip() else None
    except json.JSONDecodeError as exc:
        warnings.append(f"Файл не является корректным JSON: {exc.msg} (строка {exc.lineno}).")
        return {}, warnings

    if payload is None:
        warnings.append("Файл пуст.")
        return {}, warnings

    flat = _unwrap(payload, warnings)
    if flat is None:
        return {}, warnings

    # Document-level metadata is not form data; carrying it into `collect_values` would
    # only produce noisy "unknown field" warnings for keys we deliberately ignore.
    skipped = {"schema_version", "form_schema_version", "id", "created_at", "updated_at", "title"}
    items = [(str(k), v) for k, v in flat.items() if k not in skipped]

    values, more = collect_values(items, form_schema)
    warnings.extend(more)
    if not values:
        warnings.append("Ни один ключ не совпал с полем протокола.")
    return values, warnings


__all__ = ["parse"]
