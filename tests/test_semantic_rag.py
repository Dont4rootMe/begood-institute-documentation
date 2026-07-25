"""Контракты strong-model + semantic RAG без сети и OCR."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from protocol_quality.dictionary import load_dictionary
from protocol_quality.heavy.llm_client import VllmProvider, normalize_messages
from protocol_quality.rag.bm25 import BM25, tokenize
from protocol_quality.rag.evidence import pack_evidence
from protocol_quality.rag.index import Index
from protocol_quality.rag.query_planner import QueryPlanner
from protocol_quality.rag.retrieve import Retriever
from protocol_quality.rag.schema import Chunk
from protocol_quality.rag.semantic_judge import judge_candidate
from protocol_quality.rag.scope import load_scope
from scripts.run_traced_rag_batch import select_uniform

REPO_ROOT = Path(__file__).resolve().parents[1]


def _dictionary():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_dictionary(REPO_ROOT / "data/dictionary.json")


def _index(chunks: list[Chunk]) -> Index:
    return Index(
        vectors=np.zeros((len(chunks), 0), dtype=np.float32),
        chunks=chunks,
        bm25=BM25([tokenize(chunk.text) for chunk in chunks]),
    )


def test_train_scope_is_generated_and_closed() -> None:
    scope = load_scope(_dictionary(), "train_defects")
    assert len(scope.codes) == 28
    assert "D02" in scope.codes
    assert "D13" not in scope.codes
    assert {d.code for d in scope.scoped_dictionary(_dictionary()).defects} == scope.codes


def test_full_scope_has_route_for_every_dictionary_code() -> None:
    dictionary = _dictionary()
    scope = load_scope(dictionary, "full_defects")
    assert scope.codes == {defect.code for defect in dictionary.defects}
    assert set(scope.routes) == scope.codes


def test_planner_distinguishes_out_of_scope_from_no_rag() -> None:
    planner = QueryPlanner(load_scope(_dictionary(), "train_defects"))
    assert planner.plan("D13", values={"age": "40"}).status == "out_of_scope"
    assert planner.plan("D03", values={"age": "40"}).status == "no_rag"
    bundle = planner.plan(
        "D02",
        values={"age": "12"},
        clinical_query="H. pylori ЭГДС биопсия",
    )
    assert bundle.status == "ready"
    assert bundle.filters.population == "children"
    assert "Helicobacter pylori" in bundle.clinical_query


def test_retriever_hard_filters_scope_before_ranking() -> None:
    common = dict(
        doc_id="facts",
        doc_type="fact",
        section="diagnosis",
        population="any",
        drug="",
        chunk_type="semantic_fact",
        section_kind="diagnosis",
        defect_codes=("D02",),
    )
    chunks = [
        Chunk(
            id="train",
            text="морфологический диагноз биопсия",
            defect_scopes=("train_defects", "full_defects"),
            **common,
        ),
        Chunk(
            id="full-only",
            text="морфологический диагноз биопсия",
            defect_scopes=("full_defects",),
            **common,
        ),
    ]
    hits = Retriever(_index(chunks)).retrieve(
        "морфологический диагноз биопсия",
        defect_scope="train_defects",
        defect_code="D02",
        sparse_only=True,
    )
    assert [hit.chunk.id for hit in hits] == ["train"]


def test_exact_anchor_channel_recovers_codes_and_doses() -> None:
    chunks = [
        Chunk(
            id="code",
            doc_id="standard",
            doc_type="стандарт",
            section="Инструментальные исследования",
            population="adults",
            drug="",
            text="A03.16.001 ЭГДС, частота применения 0.76",
            chunk_type="standard_atomic",
        ),
        Chunk(
            id="other",
            doc_id="standard",
            doc_type="стандарт",
            section="Прочее",
            population="adults",
            drug="",
            text="Консультация врача общей практики",
        ),
    ]
    hits = Retriever(_index(chunks)).retrieve(
        "Найди A03.16.001",
        sparse_only=True,
    )
    assert hits[0].chunk.id == "code"
    assert hits[0].exact_rank == 0


def test_evidence_pack_is_diverse_and_keeps_ids() -> None:
    chunks = [
        Chunk(
            id=f"f{i}",
            doc_id="facts",
            doc_type="fact",
            section="diagnosis",
            population="any",
            drug="",
            text=f"fact {i}",
            chunk_type="semantic_fact",
        )
        for i in range(3)
    ]
    hits = Retriever(_index(chunks)).retrieve("fact", sparse_only=True)
    pack = pack_evidence("D02", "train_defects", hits)
    assert len(pack.hits) == 2
    assert all(evidence_id in pack.render() for evidence_id in pack.evidence_ids)


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _Http:
    def __init__(self):
        self.trust_env = True
        self.headers = {}
        self.posts = []
        self.model_gets = 0

    def get(self, url, timeout):
        self.model_gets += 1
        return _Response({"data": [{"id": "Qwen-35B"}]})

    def post(self, url, json, timeout):
        self.posts.append((url, json, timeout))
        return _Response(
            {
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"completion_tokens": 4},
            }
        )


def test_vllm_provider_preserves_contract_and_caches_models() -> None:
    http = _Http()
    provider = VllmProvider(base_url="https://example/v1/", api_key="secret", http=http)
    assert provider.list_models() == ["Qwen-35B"]
    assert provider.list_models() == ["Qwen-35B"]
    result, _ms = provider.json("Верни ok", {"type": "object"})
    assert result == {"ok": True}
    assert http.model_gets == 1
    assert http.trust_env is False
    assert http.headers["Authorization"] == "Bearer secret"
    messages = http.posts[0][1]["messages"]
    assert messages[0]["role"] == "system"
    assert "Отвечай на русском языке" in messages[0]["content"]
    assert http.posts[0][1]["temperature"] == 0.0


def test_normalize_messages_does_not_mutate_input() -> None:
    original = [{"role": "system", "content": "Доменный prompt"}]
    copied = json.loads(json.dumps(original))
    normalized = normalize_messages(original)
    assert original == copied
    assert "Доменный prompt" in normalized[0]["content"]


class _JudgeClient:
    def __init__(self, answer):
        self.answer = answer

    def json(self, prompt, schema, **kwargs):
        return self.answer, 1.0


def test_semantic_judge_requires_real_source_and_high_d02_confidence() -> None:
    chunks = [
        Chunk(
            id="source",
            doc_id="kr",
            doc_type="кр",
            section="Диагностика",
            population="adults",
            drug="",
            text="Морфологическое подтверждение диагноза.",
            chunk_type="source_passage",
        ),
        Chunk(
            id="fact",
            doc_id="facts",
            doc_type="fact",
            section="D02",
            population="any",
            drug="",
            text="D02 policy",
            chunk_type="defect_evidence",
        ),
    ]
    pack = pack_evidence(
        "D02",
        "train_defects",
        Retriever(_index(chunks)).retrieve(
            "подтверждение диагноза D02 policy", sparse_only=True
        ),
    )
    base = {
        "code": "D02",
        "decision": "emit",
        "confidence": "high",
        "protocol_quote": "Хронический гастрит",
        "evidence_ids": ["source"],
        "reason": "Диагноз не поддержан данными протокола",
        "needs_human_review": True,
    }
    decision = judge_candidate(
        _JudgeClient(base),
        code="D02",
        section_text="Хронический гастрит",
        context={},
        guidance="Проверить обоснование",
        question="Обоснован?",
        pack=pack,
    )
    assert decision is not None

    medium = {**base, "confidence": "medium"}
    assert (
        judge_candidate(
            _JudgeClient(medium),
            code="D02",
            section_text="Хронический гастрит",
            context={},
            guidance="Проверить",
            question="Обоснован?",
            pack=pack,
        )
        is None
    )

    synthetic_only = {**base, "evidence_ids": ["fact"]}
    assert (
        judge_candidate(
            _JudgeClient(synthetic_only),
            code="D02",
            section_text="Хронический гастрит",
            context={},
            guidance="Проверить",
            question="Обоснован?",
            pack=pack,
        )
        is None
    )


def test_batch_selection_is_uniform_and_limits_empty_fields() -> None:
    selected = select_uniform(
        REPO_ROOT / "data/dataset/dataset.xlsx",
        split="train",
        count=10,
        max_empty=1,
    )
    assert [row["score"] for row in selected] == [16, 24, 34, 44, 53, 62, 72, 81, 94, 100]
    assert all(row["empty_fields"] <= 1 for row in selected)
    assert len({row["row_id"] for row in selected}) == 10


def test_batch_selection_can_filter_augmented_source() -> None:
    selected = select_uniform(
        REPO_ROOT / "data/dataset/dataset_augmented_v2.xlsx",
        split="train",
        count=10,
        max_empty=0,
        source="synthetic_aug_v2",
    )
    assert len(selected) == 10
    assert all(row["source"] == "synthetic_aug_v2" for row in selected)
    assert all(row["empty_fields"] == 0 for row in selected)
