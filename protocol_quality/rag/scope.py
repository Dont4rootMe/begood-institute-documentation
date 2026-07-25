"""Scope дефектов: закрывает кандидатов и retrieval до вызова модели.

`train_defects` воспроизводит train-эксперимент и берёт коды только из
версионируемого артефакта. `full_defects` берёт актуальный словарь целиком. Фильтрация
готового ответа намеренно недостаточна: вызывающий получает уже суженный Dictionary,
поэтому чужие коды не попадают ни в prompt, ни в JSON enum.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Mapping

from protocol_quality.contracts import Dictionary

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCOPE_FILE = REPO_ROOT / "data" / "knowledge" / "defect_scopes" / "train_defects.json"
ROUTES_FILE = REPO_ROOT / "data" / "knowledge" / "defect_routes.json"

ScopeName = Literal["train_defects", "full_defects"]
RouteStatus = Literal[
    "structural_only",
    "protocol_semantic",
    "clinical_rag",
    "standard_rag",
    "rag_required",
    "rag_optional",
    "unsupported",
]

DEFAULT_SCOPE: ScopeName = "train_defects"
VALID_SCOPES = frozenset(("train_defects", "full_defects"))


class DefectScopeError(RuntimeError):
    """Scope-артефакт отсутствует, противоречив или выбран неизвестный режим."""


@dataclass(frozen=True, slots=True)
class RouteProfile:
    code: str
    route: RouteStatus
    doc_types: tuple[str, ...] = ()
    section_kinds: tuple[str, ...] = ()
    chunk_types: tuple[str, ...] = ()

    @property
    def uses_rag(self) -> bool:
        return self.route in {"clinical_rag", "standard_rag", "rag_required", "rag_optional"}


@dataclass(frozen=True, slots=True)
class DefectScope:
    name: ScopeName
    codes: frozenset[str]
    routes: Mapping[str, RouteProfile]

    def contains(self, code: str) -> bool:
        return code in self.codes

    def route_for(self, code: str) -> RouteProfile | None:
        return self.routes.get(code) if code in self.codes else None

    def scoped_dictionary(self, dictionary: Dictionary) -> Dictionary:
        """Вернуть словарь, в котором физически отсутствуют коды вне scope."""
        return replace(
            dictionary,
            defects=tuple(defect for defect in dictionary.defects if defect.code in self.codes),
        )


def configured_scope() -> ScopeName:
    raw = os.environ.get("BEGOOD_DEFECT_SCOPE", DEFAULT_SCOPE).strip()
    if raw not in VALID_SCOPES:
        raise DefectScopeError(
            f"Неизвестный BEGOOD_DEFECT_SCOPE={raw!r}; допустимы {sorted(VALID_SCOPES)}"
        )
    return raw  # type: ignore[return-value]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text("utf-8"))
    except FileNotFoundError as exc:
        raise DefectScopeError(f"Не найден scope-артефакт: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise DefectScopeError(f"Не удалось прочитать scope-артефакт {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise DefectScopeError(f"Scope-артефакт {path} должен быть JSON-объектом")
    return raw


def _routes(path: Path = ROUTES_FILE) -> dict[str, dict[str, RouteProfile]]:
    raw = _read_json(path)
    scopes = raw.get("scopes")
    if not isinstance(scopes, dict):
        raise DefectScopeError(f"{path}: отсутствует объект scopes")
    result: dict[str, dict[str, RouteProfile]] = {}
    for scope_name, items in scopes.items():
        if not isinstance(items, dict):
            raise DefectScopeError(f"{path}: scopes.{scope_name} должен быть объектом")
        result[scope_name] = {}
        for code, item in items.items():
            if not isinstance(item, dict) or not item.get("route"):
                raise DefectScopeError(f"{path}: нет route для {scope_name}.{code}")
            result[scope_name][code] = RouteProfile(
                code=code,
                route=item["route"],
                doc_types=tuple(item.get("doc_types") or ()),
                section_kinds=tuple(item.get("section_kinds") or ()),
                chunk_types=tuple(item.get("chunk_types") or ()),
            )
    return result


def load_scope(
    dictionary: Dictionary,
    name: ScopeName | None = None,
    *,
    train_scope_file: Path = TRAIN_SCOPE_FILE,
    routes_file: Path = ROUTES_FILE,
) -> DefectScope:
    selected = name or configured_scope()
    dictionary_codes = {defect.code for defect in dictionary.defects}
    if selected == "train_defects":
        raw = _read_json(train_scope_file)
        codes = frozenset(str(code) for code in raw.get("codes") or ())
        if not codes:
            raise DefectScopeError(f"{train_scope_file}: список codes пуст")
    else:
        codes = frozenset(dictionary_codes)

    unknown = codes - dictionary_codes
    if unknown:
        raise DefectScopeError(
            f"Scope {selected} содержит коды вне data/dictionary.json: {sorted(unknown)}"
        )

    route_map = _routes(routes_file).get(selected, {})
    missing_routes = codes - route_map.keys()
    if missing_routes:
        raise DefectScopeError(
            f"Для scope {selected} отсутствуют routes: {sorted(missing_routes)}"
        )
    return DefectScope(name=selected, codes=codes, routes=route_map)


__all__ = [
    "DEFAULT_SCOPE",
    "DefectScope",
    "DefectScopeError",
    "RouteProfile",
    "ScopeName",
    "configured_scope",
    "load_scope",
]
