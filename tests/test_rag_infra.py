"""RAG-инфраструктура: BM25, гибридный ретрив, чанк. Без сети и без индекса на диске.

Проверяется ПОВЕДЕНИЕ инфраструктуры, а не качество на корпусе (для качества — замер на
базовом датасете в разборе). Индекс здесь строится синтетически в памяти, чтобы тесты
шли в CI без Ollama и без собранного `data/knowledge/index/`.
"""

from __future__ import annotations

import numpy as np

from protocol_quality.rag.bm25 import BM25, tokenize
from protocol_quality.rag.index import Index
from protocol_quality.rag.retrieve import Retriever
from protocol_quality.rag.schema import Chunk


# --- BM25 ---------------------------------------------------------------------


def test_tokenizer_keeps_dotted_codes_as_one_token() -> None:
    """Точные якоря (`k29.3`, `a02bc`) — единый токен, иначе разреженный канал их теряет."""
    toks = tokenize("Код K29.3 и группа A02BC, тест H. pylori")
    assert "k29.3" in toks
    assert "a02bc" in toks
    assert "pylori" in toks


def test_bm25_ranks_the_document_that_contains_the_query_term() -> None:
    docs = [tokenize(t) for t in (
        "омепразол ингибитор протонного насоса",
        "эзофагогастродуоденоскопия биопсия желудка",
        "общий анализ крови гемоглобин",
    )]
    bm25 = BM25(docs)
    top = bm25.top("биопсия желудка", k=3)
    assert top, "должен найтись хотя бы один документ"
    assert top[0][0] == 1  # документ про биопсию — первый


def test_bm25_empty_query_scores_zero_everywhere() -> None:
    bm25 = BM25([tokenize("а б в"), tokenize("г д е")])
    assert bm25.score("") == [0.0, 0.0]


def test_bm25_survives_json_round_trip() -> None:
    docs = [tokenize("омепразол взаимодействие"), tokenize("эгдс биопсия")]
    original = BM25(docs)
    restored = BM25.from_dict(original.to_dict())
    assert restored.score("биопсия") == original.score("биопсия")


# --- Chunk --------------------------------------------------------------------


def test_chunk_round_trips_through_dict() -> None:
    chunk = Chunk(
        id="doc#0", doc_id="doc", doc_type="грлс", section="Противопоказания",
        population="any", drug="омепразол", text="детский возраст до 2 лет",
    )
    assert Chunk.from_dict(chunk.to_dict()) == chunk


# --- Retriever (synthetic index) ---------------------------------------------


def _chunk(i: int, **kw) -> Chunk:
    base = dict(id=f"c{i}", doc_id="d", doc_type="кр", section="s",
                population="any", drug="", text="текст")
    base.update(kw)
    return Chunk(**base)


def _index(chunks: list[Chunk]) -> Index:
    vectors = np.zeros((len(chunks), 4), dtype=np.float32)  # не нужны для sparse_only
    bm25 = BM25([tokenize(c.text) for c in chunks])
    return Index(vectors=vectors, chunks=chunks, bm25=bm25)


def test_retriever_filters_by_metadata_before_ranking() -> None:
    """Запрос про препарат идёт ТОЛЬКО в его инструкцию, не в чужой документ."""
    chunks = [
        _chunk(0, doc_type="грлс", drug="омепразол", section="Противопоказания",
               text="омепразол детский возраст до 2 лет противопоказан"),
        _chunk(1, doc_type="грлс", drug="пантопразол", section="Противопоказания",
               text="пантопразол детский возраст противопоказан"),
        _chunk(2, doc_type="кр", text="омепразол упоминается в рекомендациях"),
    ]
    r = Retriever(_index(chunks))
    hits = r.retrieve("детский возраст противопоказан", drug="омепразол",
                      doc_type="грлс", sparse_only=True)
    assert hits, "должен быть результат в отфильтрованном подмножестве"
    assert all(h.chunk.drug == "омепразол" for h in hits)


def test_retriever_population_filter_admits_any() -> None:
    """«any»-фрагмент (инструкция, шапка) подходит любой population."""
    chunks = [
        _chunk(0, population="adults", text="взрослая рекомендация гастрит"),
        _chunk(1, population="children", text="детская рекомендация гастрит"),
        _chunk(2, population="any", text="общая рекомендация гастрит"),
    ]
    r = Retriever(_index(chunks))
    hits = r.retrieve("гастрит", population="children", sparse_only=True)
    pops = {h.chunk.population for h in hits}
    assert "adults" not in pops
    assert pops <= {"children", "any"}


def test_retriever_empty_candidate_set_returns_empty() -> None:
    r = Retriever(_index([_chunk(0, doc_type="кр")]))
    assert r.retrieve("что угодно", drug="несуществующий", sparse_only=True) == []
