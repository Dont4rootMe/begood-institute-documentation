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
from typing import Any, Iterable

import numpy as np

from protocol_quality.rag import embeddings
from protocol_quality.rag.index import Index
from protocol_quality.rag.schema import Chunk

RRF_K = 60
DEFAULT_DENSE_K = 8
DEFAULT_SPARSE_K = 8
DEFAULT_TOP_K = 5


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
    ) -> np.ndarray:
        """Индексы чанков, прошедших фильтр по метаданным."""
        sections = {section} if isinstance(section, str) else (set(section) if section else None)
        keep: list[int] = []
        for i, chunk in enumerate(self.index.chunks):
            if doc_type is not None and chunk.doc_type != doc_type:
                continue
            if population is not None and chunk.population not in (population, "any"):
                continue
            if drug is not None and chunk.drug != drug:
                continue
            if sections is not None and chunk.section not in sections:
                continue
            keep.append(i)
        return np.asarray(keep, dtype=np.int64)

    def retrieve(
        self,
        query: str,
        *,
        k: int = DEFAULT_TOP_K,
        dense_k: int = DEFAULT_DENSE_K,
        sparse_k: int = DEFAULT_SPARSE_K,
        doc_type: str | None = None,
        population: str | None = None,
        drug: str | None = None,
        section: Iterable[str] | str | None = None,
        sparse_only: bool = False,
    ) -> list[Hit]:
        """Топ-k фрагментов под запрос с учётом фильтров. Пусто → пустой список.

        `sparse_only=True` отключает плотный канал: для точных якорей (имя препарата,
        код) BM25 самодостаточен, а эмбеддинг требует поднятого Ollama. Если сервер
        недоступен, плотный канал молча деградирует до sparse-only, а не валит запрос —
        потеря канала хуже деградации, но лучше падения.
        """
        candidates = self._candidates(
            doc_type=doc_type, population=population, drug=drug, section=section
        )
        if candidates.size == 0:
            return []

        dense_order: list[int] = []
        if not sparse_only:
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

        # RRF: позиция внутри candidates → глобальный индекс чанка → вклад.
        fused: dict[int, float] = {}
        dense_rank: dict[int, int] = {}
        sparse_rank: dict[int, int] = {}
        for rank, pos in enumerate(dense_order):
            gi = int(candidates[pos])
            fused[gi] = fused.get(gi, 0.0) + 1.0 / (RRF_K + rank)
            dense_rank[gi] = rank
        for rank, pos in enumerate(sparse_order):
            gi = int(candidates[pos])
            fused[gi] = fused.get(gi, 0.0) + 1.0 / (RRF_K + rank)
            sparse_rank[gi] = rank

        ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]
        return [
            Hit(
                chunk=self.index.chunks[gi],
                score=score,
                dense_rank=dense_rank.get(gi),
                sparse_rank=sparse_rank.get(gi),
            )
            for gi, score in ordered
        ]


__all__ = ["DEFAULT_TOP_K", "Hit", "RRF_K", "Retriever"]
