"""Scope-aware query bundles для semantic RAG."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from protocol_quality.rag.scope import DefectScope

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPANSIONS_FILE = REPO_ROOT / "data" / "knowledge" / "query_expansions.json"


@dataclass(frozen=True, slots=True)
class QueryFilters:
    doc_types: tuple[str, ...] = ()
    population: str | None = None
    section_kinds: tuple[str, ...] = ()
    drugs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class QueryBundle:
    defect_code: str
    defect_scope: str
    status: str
    route: str | None = None
    clinical_query: str = ""
    keyword_query: str = ""
    negative_query: str = ""
    filters: QueryFilters = field(default_factory=QueryFilters)
    expected_chunk_types: tuple[str, ...] = ()


def population_from_protocol(values: Mapping[str, Any]) -> str:
    age = str(values.get("age") or "").lower()
    match = re.search(r"\d+", age)
    if "мес" in age or (match and int(match.group()) < 18):
        return "children"
    return "adults"


class QueryPlanner:
    def __init__(
        self,
        scope: DefectScope,
        *,
        expansions_file: Path = EXPANSIONS_FILE,
    ) -> None:
        self.scope = scope
        try:
            raw = json.loads(expansions_file.read_text("utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            raw = {}
        self.expansions: dict[str, tuple[str, ...]] = {
            str(key): tuple(str(value) for value in values)
            for key, values in raw.items()
            if isinstance(values, list)
        }

    def expand(self, query: str) -> str:
        low = query.lower()
        additions: list[str] = []
        for anchor, variants in self.expansions.items():
            if anchor.lower() in low or any(variant.lower() in low for variant in variants):
                additions.extend((anchor, *variants))
        return " ".join(dict.fromkeys((query, *additions)))

    def plan(
        self,
        defect_code: str,
        *,
        values: Mapping[str, Any],
        clinical_query: str = "",
        keyword_query: str = "",
        negative_query: str = "",
        drug: str | None = None,
    ) -> QueryBundle:
        if not self.scope.contains(defect_code):
            return QueryBundle(
                defect_code=defect_code,
                defect_scope=self.scope.name,
                status="out_of_scope",
            )
        profile = self.scope.route_for(defect_code)
        assert profile is not None
        if not profile.uses_rag:
            return QueryBundle(
                defect_code=defect_code,
                defect_scope=self.scope.name,
                status="no_rag",
                route=profile.route,
            )
        return QueryBundle(
            defect_code=defect_code,
            defect_scope=self.scope.name,
            status="ready",
            route=profile.route,
            clinical_query=self.expand(clinical_query),
            keyword_query=self.expand(keyword_query or clinical_query),
            negative_query=negative_query,
            filters=QueryFilters(
                doc_types=profile.doc_types,
                population=population_from_protocol(values),
                section_kinds=profile.section_kinds,
                drugs=(drug,) if drug else (),
            ),
            expected_chunk_types=profile.chunk_types,
        )


__all__ = [
    "QueryBundle",
    "QueryFilters",
    "QueryPlanner",
    "population_from_protocol",
]
