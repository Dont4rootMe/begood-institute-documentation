"""Loading and validating the closed vocabulary in `data/dictionary.json`.

The dictionary is the single source of truth for what the engine is allowed to say:
seven weighted criteria, three statuses, three score bands and a fixed list of defect
codes. Everything downstream reads from it — scoring, the sidebar, the colour of a row.
A broken dictionary is therefore not a small bug, it is a system that silently grades
wrong.

So validation happens at LOAD time and it fails LOUDLY. Every check below raises
`DictionaryError` with a message that NAMES the offending value: "Invalid dictionary"
sends the reader back to a 200-line JSON file with no lead, while "сумма весов
критериев равна 99, ожидается 100" is a fix. The messages are Russian because the
person who edits this file is on the medical side of the project.

Validation order is deliberate: structure, then identity (duplicates, unknown
references), then per-band range sanity, and only then whole-range coverage. A band
with `min > max` must be reported as an inverted range and not as a downstream
"score 88 is not covered by any band" — the second message is true but useless.

ONE CHECK WARNS INSTEAD OF RAISING: a hole in band coverage. The ТЗ's own ranges
(88-100 / 60-87 / <=58) leave 59 uncovered, and `dictionary.json` reproduces them
faithfully rather than papering over the gap, so raising here would mean the shipped
dictionary cannot load. Overlaps still raise — two bands claiming one score is a
contradiction, not an open question.

The file itself is GENERATED from `data/dataset/reference.xlsx`. These checks exist for
the day someone edits it by hand anyway.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Mapping

from protocol_quality.contracts import SCHEMA_VERSION, Dictionary

#: The three statuses are a closed set shared with the frontend's `StatusId`. They are
#: the Russian colour words because §6 of the ТЗ emits them literally — see `contracts`.
KNOWN_STATUS_IDS: frozenset[str] = frozenset({"зелёный", "жёлтый", "красный"})

#: A defect definition is never «зелёный»: the ABSENCE of defects is what makes a
#: criterion green. This mirrors the `Severity` alias in `contracts`.
KNOWN_SEVERITIES: frozenset[str] = frozenset({"жёлтый", "красный"})

#: Where a defect definition came from; mirrors `DefectSource` in `contracts`.
KNOWN_DEFECT_SOURCES: frozenset[str] = frozenset({"reference", "dataset_only"})

#: The criteria are closed at seven — the ТЗ names them and reference.xlsx lists exactly
#: these. A dictionary with six or eight is a different product.
EXPECTED_CRITERIA_COUNT = 7

#: The three score bands, likewise closed.
KNOWN_BAND_IDS: frozenset[str] = frozenset({"good", "medium", "poor"})

#: Criterion weights are points out of this total. The whole score is expressible as
#: "N out of 100" only because the weights sum to exactly this.
TOTAL_WEIGHT = 100

#: Lowest and highest score a band may mention.
MIN_SCORE = 0
MAX_SCORE = 100

_REQUIRED_TOP_LEVEL_KEYS = ("criteria", "statuses", "bands", "defects")


class DictionaryError(Exception):
    """The vocabulary is unusable.

    One failure type for every way the file can be wrong — missing, malformed JSON,
    structurally invalid, or internally inconsistent — so a caller has exactly one thing
    to catch when it wants to say "the app cannot start".
    """


#: Parsed dictionaries, keyed by (resolved path, mtime_ns, size).
#:
#: The identity of the file is part of the key rather than just its path, so editing
#: `dictionary.json` and restarting nothing still picks up the change, and so a test
#: that writes a deliberately broken dictionary is never served a cached good one.
#: `Dictionary` is frozen and holds only tuples, so sharing one instance across callers
#: is safe.
_CACHE: dict[tuple[str, int, int], Dictionary] = {}


def load_dictionary(path: str | Path) -> Dictionary:
    """Read, validate and cache `data/dictionary.json`.

    Raises `DictionaryError` — never `JSONDecodeError`, `KeyError` or `OSError` — so the
    caller handles a single failure mode regardless of how the file broke.
    """
    resolved = Path(path)

    try:
        stat = resolved.stat()
    except FileNotFoundError as exc:
        raise DictionaryError(f"Файл словаря не найден: {resolved}") from exc
    except OSError as exc:
        raise DictionaryError(f"Не удалось прочитать файл словаря {resolved}: {exc}") from exc

    key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    try:
        text = resolved.read_text(encoding="utf-8")
    except OSError as exc:
        raise DictionaryError(f"Не удалось прочитать файл словаря {resolved}: {exc}") from exc

    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DictionaryError(
            f"Файл словаря {resolved.name} содержит некорректный JSON "
            f"(строка {exc.lineno}, позиция {exc.colno}): {exc.msg}"
        ) from exc

    dictionary = parse_dictionary(raw, source=resolved.name)
    _CACHE[key] = dictionary
    return dictionary


def parse_dictionary(raw: Any, source: str = "dictionary.json") -> Dictionary:
    """Turn already-decoded JSON into a validated `Dictionary`.

    Split out from `load_dictionary` so the vocabulary can also be validated in memory —
    for instance when it arrives from somewhere other than a file.
    """
    if not isinstance(raw, Mapping):
        raise DictionaryError(
            f"Словарь {source}: ожидался JSON-объект, получено {type(raw).__name__}."
        )

    for key in _REQUIRED_TOP_LEVEL_KEYS:
        if key not in raw:
            raise DictionaryError(f"Словарь {source}: отсутствует обязательный ключ «{key}».")
        if not isinstance(raw[key], list):
            raise DictionaryError(
                f"Словарь {source}: ключ «{key}» должен быть списком, "
                f"получено {type(raw[key]).__name__}."
            )
        if not raw[key]:
            raise DictionaryError(f"Словарь {source}: список «{key}» пуст.")

    try:
        dictionary = Dictionary.from_dict(raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise DictionaryError(
            f"Словарь {source}: не удалось разобрать структуру — {type(exc).__name__}: {exc}"
        ) from exc

    _validate_schema_version(dictionary, source)
    _validate_criteria(dictionary, source)
    _validate_statuses(dictionary, source)
    _validate_bands(dictionary, source)
    _validate_defects(dictionary, source)
    return dictionary


# --- Individual validators ----------------------------------------------------


def _validate_schema_version(dictionary: Dictionary, source: str) -> None:
    if dictionary.schema_version != SCHEMA_VERSION:
        raise DictionaryError(
            f"Словарь {source}: schema_version={dictionary.schema_version}, "
            f"поддерживается только {SCHEMA_VERSION}."
        )


def _validate_criteria(dictionary: Dictionary, source: str) -> None:
    if len(dictionary.criteria) != EXPECTED_CRITERIA_COUNT:
        raise DictionaryError(
            f"Словарь {source}: критериев {len(dictionary.criteria)}, "
            f"ожидается {EXPECTED_CRITERIA_COUNT} — ровно те, что перечислены в "
            f"листе «Критерии и веса» справочника."
        )

    seen: set[str] = set()
    seen_codes: set[str] = set()
    seen_labels: set[str] = set()
    for criterion in dictionary.criteria:
        if not criterion.id:
            raise DictionaryError(f"Словарь {source}: у критерия пустой id.")
        if criterion.id in seen:
            raise DictionaryError(
                f"Словарь {source}: дублирующийся id критерия «{criterion.id}»."
            )
        seen.add(criterion.id)

        if not criterion.code:
            raise DictionaryError(
                f"Словарь {source}: у критерия «{criterion.id}» пустой код заказчика."
            )
        if criterion.code in seen_codes:
            raise DictionaryError(
                f"Словарь {source}: дублирующийся код критерия «{criterion.code}»."
            )
        seen_codes.add(criterion.code)

        # The label is not decoration: it is the key under «критерии» in the §6 output
        # and it is matched literally against the reference labelling. Two criteria
        # sharing one would collapse into a single key and silently lose a row.
        if not criterion.label:
            raise DictionaryError(
                f"Словарь {source}: у критерия «{criterion.id}» пустое название."
            )
        if criterion.label in seen_labels:
            raise DictionaryError(
                f"Словарь {source}: дублирующееся название критерия "
                f"«{criterion.label}» — названия критериев уходят в вывод как ключи "
                f"и обязаны быть уникальными."
            )
        seen_labels.add(criterion.label)

        if criterion.weight < 0:
            raise DictionaryError(
                f"Словарь {source}: отрицательный вес у критерия «{criterion.id}»: "
                f"{criterion.weight}."
            )

    total = sum(c.weight for c in dictionary.criteria)
    if total != TOTAL_WEIGHT:
        raise DictionaryError(
            f"Словарь {source}: сумма весов критериев равна {total}, "
            f"ожидается {TOTAL_WEIGHT}."
        )

    orders = [c.order for c in dictionary.criteria]
    expected_orders = list(range(1, len(dictionary.criteria) + 1))
    if sorted(orders) != expected_orders:
        raise DictionaryError(
            f"Словарь {source}: поле order критериев должно быть перестановкой "
            f"{expected_orders}, получено {orders}."
        )
    if orders != expected_orders:
        raise DictionaryError(
            f"Словарь {source}: критерии должны быть перечислены в порядке order "
            f"{expected_orders}, получено {orders}. Клиент отображает список как есть "
            f"и не сортирует его сам."
        )

    weights = [c.weight for c in dictionary.criteria]
    if weights != sorted(weights, reverse=True):
        raise DictionaryError(
            f"Словарь {source}: критерии должны идти по убыванию веса, "
            f"получено {weights}."
        )


def _validate_statuses(dictionary: Dictionary, source: str) -> None:
    ids = [s.id for s in dictionary.statuses]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise DictionaryError(
            f"Словарь {source}: дублирующиеся статусы: {sorted(duplicates)}."
        )

    unknown = set(ids) - KNOWN_STATUS_IDS
    if unknown:
        raise DictionaryError(
            f"Словарь {source}: неизвестные статусы {sorted(unknown)}; "
            f"допустимы только {sorted(KNOWN_STATUS_IDS)}."
        )

    missing = KNOWN_STATUS_IDS - set(ids)
    if missing:
        raise DictionaryError(
            f"Словарь {source}: отсутствуют обязательные статусы {sorted(missing)}."
        )


def _validate_bands(dictionary: Dictionary, source: str) -> None:
    ids = [b.id for b in dictionary.bands]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise DictionaryError(
            f"Словарь {source}: дублирующиеся диапазоны оценок (band): {sorted(duplicates)}."
        )

    unknown = set(ids) - KNOWN_BAND_IDS
    if unknown:
        raise DictionaryError(
            f"Словарь {source}: неизвестные диапазоны оценок (band) {sorted(unknown)}; "
            f"допустимы только {sorted(KNOWN_BAND_IDS)}."
        )

    missing = KNOWN_BAND_IDS - set(ids)
    if missing:
        raise DictionaryError(
            f"Словарь {source}: отсутствуют обязательные диапазоны оценок (band) "
            f"{sorted(missing)}."
        )

    # Per-band sanity first, so an inverted range is reported as such instead of
    # surfacing later as an unexplained hole in the coverage scan.
    for band in dictionary.bands:
        if band.min > band.max:
            raise DictionaryError(
                f"Словарь {source}: диапазон «{band.id}» перевёрнут: "
                f"min={band.min} больше max={band.max}."
            )
        if band.min < MIN_SCORE or band.max > MAX_SCORE:
            raise DictionaryError(
                f"Словарь {source}: диапазон «{band.id}» выходит за пределы "
                f"{MIN_SCORE}..{MAX_SCORE}: min={band.min}, max={band.max}."
            )

    # Exhaustive rather than by inspecting the endpoints: 101 integers is a cheap proof,
    # and it keeps holding if the client redraws the boundaries.
    gaps: list[int] = []
    overlaps: list[tuple[int, tuple[str, ...]]] = []
    for total in range(MIN_SCORE, MAX_SCORE + 1):
        matches = tuple(b.id for b in dictionary.bands if b.min <= total <= b.max)
        if not matches:
            gaps.append(total)
        elif len(matches) > 1:
            overlaps.append((total, matches))

    if overlaps:
        first, matches = overlaps[0]
        values = [total for total, _ in overlaps]
        raise DictionaryError(
            f"Словарь {source}: диапазоны оценок пересекаются — значение {first} "
            f"попадает сразу в {list(matches)}; всего пересечений: {_summarise(values)}."
        )

    # A GAP WARNS, IT DOES NOT RAISE. The ТЗ's ranges are 88-100 / 60-87 / <=58, which
    # leave 59 uncovered, and the shipped dictionary reproduces them exactly — closing
    # the hole here would mean quietly deciding a question that belongs to the customer.
    # `scoring.resolve_band` handles an uncovered total by falling back to the nearest
    # band; this warning is what makes the gap visible rather than merely survivable.
    if gaps:
        warnings.warn(
            f"Словарь {source}: в диапазонах оценок разрыв — значения "
            f"{_summarise(gaps)} не покрыты ни одним band. Это известный пробел ТЗ "
            f"(88-100 / 60-87 / <=58), вопрос заказчику открыт; scoring использует для "
            f"таких баллов ближайший диапазон.",
            RuntimeWarning,
            stacklevel=2,
        )


def _validate_defects(dictionary: Dictionary, source: str) -> None:
    known_criteria = {c.id for c in dictionary.criteria}
    seen: set[str] = set()
    seen_labels: dict[str, str] = {}

    for defect in dictionary.defects:
        if not defect.code:
            raise DictionaryError(f"Словарь {source}: у дефекта пустой код.")
        if defect.code in seen:
            raise DictionaryError(
                f"Словарь {source}: дублирующийся код дефекта «{defect.code}»."
            )
        seen.add(defect.code)

        if defect.criterion_id not in known_criteria:
            raise DictionaryError(
                f"Словарь {source}: дефект «{defect.code}» ссылается на неизвестный "
                f"критерий «{defect.criterion_id}»."
            )

        if defect.severity not in KNOWN_SEVERITIES:
            raise DictionaryError(
                f"Словарь {source}: у дефекта «{defect.code}» неизвестная серьёзность "
                f"(severity) «{defect.severity}»; допустимы только "
                f"{sorted(KNOWN_SEVERITIES)}."
            )

        if defect.source not in KNOWN_DEFECT_SOURCES:
            raise DictionaryError(
                f"Словарь {source}: у дефекта «{defect.code}» неизвестный источник "
                f"(source) «{defect.source}»; допустимы только "
                f"{sorted(KNOWN_DEFECT_SOURCES)}."
            )

        if not defect.label:
            raise DictionaryError(
                f"Словарь {source}: у дефекта «{defect.code}» пустая формулировка (label)."
            )

        # The formulation is the identity of a defect in the output: §6 emits it
        # verbatim and the reference labelling is matched against it as a string. Two
        # codes sharing one formulation would be indistinguishable downstream — the
        # report could not say which of them was found, and a duplicate is almost always
        # a copy-paste that also duplicates the deduction.
        previous = seen_labels.get(defect.label)
        if previous is not None:
            raise DictionaryError(
                f"Словарь {source}: дефекты «{previous}» и «{defect.code}» имеют "
                f"одинаковую формулировку «{defect.label}»; формулировка — это "
                f"идентификатор дефекта в отчёте и обязана быть уникальной."
            )
        seen_labels[defect.label] = defect.code

    # A criterion with no way to fail can only ever be graded norm, which would make its
    # weight dead points that quietly inflate every score.
    covered = {d.criterion_id for d in dictionary.defects}
    uncovered = sorted(known_criteria - covered)
    if uncovered:
        raise DictionaryError(
            f"Словарь {source}: у критериев {uncovered} нет ни одного кода дефекта — "
            f"они не могут быть оценены иначе как «норма»."
        )


def _summarise(values: list[int]) -> str:
    """Collapse a sorted run of integers into `58-60` so an error message about a wide
    hole stays one line long."""
    if not values:
        return ""
    runs: list[tuple[int, int]] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        runs.append((start, previous))
        start = previous = value
    runs.append((start, previous))
    return ", ".join(str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in runs)


__all__ = [
    "EXPECTED_CRITERIA_COUNT",
    "KNOWN_BAND_IDS",
    "KNOWN_DEFECT_SOURCES",
    "KNOWN_SEVERITIES",
    "KNOWN_STATUS_IDS",
    "MAX_SCORE",
    "MIN_SCORE",
    "TOTAL_WEIGHT",
    "DictionaryError",
    "load_dictionary",
    "parse_dictionary",
]
