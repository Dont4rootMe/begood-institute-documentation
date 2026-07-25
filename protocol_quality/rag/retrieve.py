"""Гибридный ретрив: плотный ⊕ разреженный, слияние RRF, фильтр по метаданным.

## Формула

Каждый канал даёт свой топ; сливаем Reciprocal Rank Fusion: вклад документа =
`1/(RRF_K + rank)` по каждому каналу, где rank — позиция в этом канале (с нуля). Складываем
вклады. RRF не требует калибровки шкал: косинус bge-m3 и балл BM25 несравнимы напрямую, а
ранги — сравнимы. `RRF_K = 60` — стандартное значение из статьи Cormack et al.

## Фильтр ДО ранжирования

Запрос про противопоказания идёт в ГРЛС нужного препарата, про обоснование диагноза — в
КР нужной population. Фильтр сужает КАНДИДАТОВ до ранжирования: незачем ранжировать весь
корпус, чтобы потом выкинуть чужое, и мусорный сосед из другого документа не должен
вытеснять релевантный из целевого. «any»-фрагменты (инструкция, шапка стандарта) подходят
любой population.

## «Мало из каждого»

Плотный топ-8 ⊕ разреженный топ-8 → итоговый топ-5. Брать много из каждого канала
бессмысленно: хвост ранга даёт исчезающий вклад RRF, а цитата врачу нужна короткая и
точная, а не десять «примерно похожих».
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable

import numpy as np

from protocol_quality.rag import embeddings
from protocol_quality.rag.index import Index
from protocol_quality.rag.schema import Chunk

RRF_K = 60
DEFAULT_DENSE_K = 8
DEFAULT_SPARSE_K = 8
DEFAULT_TOP_K = 5
DEFAULT_SEMANTIC_CHANNEL_K = 20

_EXACT_ANCHOR_RE = re.compile(
    r"\b(?:[A-ZА-Я]\d{2}(?:\.\d+){0,3}|[A-ZА-Я]\d{2}[A-ZА-Я]{1,3}|"
    r"\d+(?:[.,]\d+)?\s*(?:мг|мл|мкг|г)|\d+\s*(?:дн(?:ей|я)?|недел[ьяи]))\b",
    re.IGNORECASE,
)
_PHRASE_ANCHORS = ("h. pylori", "helicobacter pylori", "эгдс", "фгдс")


@dataclass(frozen=True, slots=True)
class Hit:
    """Найденный фрагмент с итоговым баллом слияния и позициями в каналах.

    `chunk.text` — то, что уходит в цитату-обоснование дефекта. Ранги в каналах хранятся
    для объяснимости (можно показать, что фрагмент подтверждён и плотным, и разреженным
    поиском, а не выскочил из одного).
    """

    chunk: Chunk
    score: float
    dense_rank: int | None
    sparse_rank: int | None
    exact_rank: int | None = None


class Retriever:
    """Гибридный поиск поверх загруженного `Index`. Один запрос — один вызов `retrieve`."""

    def __init__(self, index: Index, *, client: Any | None = None) -> None:
        self.index = index
        self._client = client

    def _candidates(
        self,
        *,
        doc_type: str | None,
        population: str | None,
        drug: str | None,
        section: Iterable[str] | str | None,
        doc_types: Iterable[str] | None,
        section_kind: Iterable[str] | str | None,
        chunk_types: Iterable[str] | None,
        defect_scope: str | None,
        defect_code: str | None,
    ) -> np.ndarray:
        """Индексы чанков, прошедших фильтр по метаданным."""
        sections = {section} if isinstance(section, str) else (set(section) if section else None)
        doc_type_set = set(doc_types) if doc_types else None
        section_kinds = (
            {section_kind}
            if isinstance(section_kind, str)
            else (set(section_kind) if section_kind else None)
        )
        chunk_type_set = set(chunk_types) if chunk_types else None
        keep: list[int] = []
        for i, chunk in enumerate(self.index.chunks):
            if doc_type is not None and chunk.doc_type != doc_type:
                continue
            if doc_type_set is not None and chunk.doc_type not in doc_type_set:
                continue
            if population is not None and chunk.population not in (population, "any"):
                continue
            if drug is not None and chunk.drug != drug:
                continue
            if sections is not None and chunk.section not in sections:
                continue
            if section_kinds is not None and chunk.section_kind not in section_kinds:
                continue
            if chunk_type_set is not None and chunk.chunk_type not in chunk_type_set:
                continue
            if defect_scope is not None and defect_scope not in chunk.defect_scopes:
                continue
            if defect_code is not None and chunk.defect_codes and defect_code not in chunk.defect_codes:
                continue
            if chunk.is_noise:
                continue
            keep.append(i)
        return np.asarray(keep, dtype=np.int64)

    def retrieve(
        self,
        query: str,
        *,
        k: int = DEFAULT_TOP_K,
        dense_k: int = DEFAULT_SEMANTIC_CHANNEL_K,
        sparse_k: int = DEFAULT_SEMANTIC_CHANNEL_K,
        exact_k: int = DEFAULT_SEMANTIC_CHANNEL_K,
        doc_type: str | None = None,
        doc_types: Iterable[str] | None = None,
        population: str | None = None,
        drug: str | None = None,
        section: Iterable[str] | str | None = None,
        section_kind: Iterable[str] | str | None = None,
        chunk_types: Iterable[str] | None = None,
        defect_scope: str | None = None,
        defect_code: str | None = None,
        expected_chunk_types: Iterable[str] | None = None,
        sparse_only: bool = False,
    ) -> list[Hit]:
        """Топ-k фрагментов под запрос с учётом фильтров. Пусто → пустой список.

        `sparse_only=True` отключает плотный канал: для точных якорей (имя препарата,
        код) BM25 самодостаточен, а эмбеддинг требует поднятого Ollama. Если сервер
        недоступен, плотный канал молча деградирует до sparse-only, а не валит запрос —
        потеря канала хуже деградации, но лучше падения.
        """
        candidates = self._candidates(
            doc_type=doc_type,
            doc_types=doc_types,
            population=population,
            drug=drug,
            section=section,
            section_kind=section_kind,
            chunk_types=chunk_types,
            defect_scope=defect_scope,
            defect_code=defect_code,
        )
        if candidates.size == 0:
            return []

        dense_order: list[int] = []
        if not sparse_only and self.index.vectors.ndim == 2 and self.index.vectors.shape[1] > 0:
            try:
                qvec = embeddings.embed_query(query, client=self._client)
                dense_scores = self.index.vectors[candidates] @ qvec
                dense_order = list(np.argsort(-dense_scores)[:dense_k])  # позиции в candidates
            except Exception:
                dense_order = []  # эмбеддер недоступен → только разреженный канал

        sparse_raw = self.index.bm25.score(query)
        sparse_scores = np.asarray([sparse_raw[i] for i in candidates], dtype=np.float32)
        sparse_order = [
            pos for pos in np.argsort(-sparse_scores) if sparse_scores[pos] > 0
        ][:sparse_k]

        exact_scores = np.asarray(
            [_exact_score(query, self.index.chunks[int(i)]) for i in candidates],
            dtype=np.float32,
        )
        exact_order = [
            pos for pos in np.argsort(-exact_scores) if exact_scores[pos] > 0
        ][:exact_k]

        # RRF: позиция внутри candidates → глобальный индекс чанка → вклад.
        fused: dict[int, float] = {}
        dense_rank: dict[int, int] = {}
        sparse_rank: dict[int, int] = {}
        exact_rank: dict[int, int] = {}
        for rank, pos in enumerate(dense_order):
            gi = int(candidates[pos])
            fused[gi] = fused.get(gi, 0.0) + 1.0 / (RRF_K + rank)
            dense_rank[gi] = rank
        for rank, pos in enumerate(sparse_order):
            gi = int(candidates[pos])
            fused[gi] = fused.get(gi, 0.0) + 1.0 / (RRF_K + rank)
            sparse_rank[gi] = rank
        for rank, pos in enumerate(exact_order):
            gi = int(candidates[pos])
            fused[gi] = fused.get(gi, 0.0) + 1.0 / (RRF_K + rank)
            exact_rank[gi] = rank

        expected = set(expected_chunk_types or ())
        rescored: list[tuple[int, float]] = []
        query_low = query.lower()
        for gi, score in fused.items():
            chunk = self.index.chunks[gi]
            if expected and chunk.chunk_type in expected:
                score *= 1.20
            if defect_code and defect_code in chunk.defect_codes:
                score *= 1.20
            if section_kind and chunk.section_kind in (
                {section_kind} if isinstance(section_kind, str) else set(section_kind)
            ):
                score *= 1.10
            if any(code.lower() in query_low for code in chunk.icd_codes):
                score *= 1.15
            if len(chunk.text) > 1200:
                score *= 0.90
            rescored.append((gi, score))
        ordered = sorted(rescored, key=lambda item: (-item[1], self.index.chunks[item[0]].id))[:k]
        return [
            Hit(
                chunk=self.index.chunks[gi],
                score=score,
                dense_rank=dense_rank.get(gi),
                sparse_rank=sparse_rank.get(gi),
                exact_rank=exact_rank.get(gi),
            )
            for gi, score in ordered
        ]


def _exact_score(query: str, chunk: Chunk) -> float:
    """Точный канал для кодов, доз, сроков и клинических якорей."""
    query_low = query.lower().replace(",", ".")
    text_low = chunk.text.lower().replace(",", ".")
    anchors = {match.group(0).lower().replace(",", ".") for match in _EXACT_ANCHOR_RE.finditer(query)}
    anchors.update(phrase for phrase in _PHRASE_ANCHORS if phrase in query_low)
    anchors.update(code.lower() for code in chunk.icd_codes if code.lower() in query_low)
    if chunk.mnn and chunk.mnn.lower() in query_low:
        anchors.add(chunk.mnn.lower())
    return float(sum(1 for anchor in anchors if anchor in text_low))


__all__ = ["DEFAULT_TOP_K", "Hit", "RRF_K", "Retriever"]
