"""Детерминированная упаковка найденных чанков в компактный evidence pack."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from protocol_quality.rag.retrieve import Hit


@dataclass(frozen=True, slots=True)
class EvidencePack:
    defect_code: str
    scope: str
    hits: tuple[Hit, ...]

    @property
    def evidence_ids(self) -> tuple[str, ...]:
        return tuple(hit.chunk.id for hit in self.hits)

    def render(self) -> str:
        lines = [f"EVIDENCE PACK FOR {self.defect_code} (scope={self.scope})"]
        for hit in self.hits:
            chunk = hit.chunk
            label = chunk.chunk_type or "source_passage"
            source = chunk.doc_id
            if chunk.section:
                source += f", {chunk.section}"
            if chunk.page_start:
                source += f", стр. {chunk.page_start}"
            lines.append(f"[{label} | {source} | id={chunk.id}] {chunk.text}")
        return "\n".join(lines)


_LIMITS = {
    "semantic_fact": 2,
    "defect_evidence": 1,
    "source_passage": 3,
    "standard_atomic": 2,
    "drug_section": 2,
}


def pack_evidence(
    defect_code: str,
    scope: str,
    hits: Iterable[Hit],
    *,
    max_total: int = 8,
) -> EvidencePack:
    """Собрать разнообразный pack, не позволяя одному типу вытеснить источники."""
    selected: list[Hit] = []
    counts: dict[str, int] = defaultdict(int)
    seen: set[str] = set()
    for hit in hits:
        chunk_type = hit.chunk.chunk_type or "source_passage"
        if hit.chunk.id in seen or counts[chunk_type] >= _LIMITS.get(chunk_type, 2):
            continue
        selected.append(hit)
        counts[chunk_type] += 1
        seen.add(hit.chunk.id)
        if len(selected) >= max_total:
            break
    return EvidencePack(defect_code=defect_code, scope=scope, hits=tuple(selected))


__all__ = ["EvidencePack", "pack_evidence"]
