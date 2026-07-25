"""Прогнать один размеченный протокол и сохранить полный RAG/LLM trace."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from protocol_quality.dictionary import load_dictionary  # noqa: E402
from protocol_quality.heavy import llm_client  # noqa: E402
from protocol_quality.rag.engines import LightCoreEngine, RagHeavyEngine  # noqa: E402
from protocol_quality.rag.evidence import pack_evidence  # noqa: E402
from protocol_quality.rag.index import load as load_index  # noqa: E402
from protocol_quality.rag.query_planner import QueryPlanner  # noqa: E402
from protocol_quality.rag.retrieve import Retriever  # noqa: E402
from protocol_quality.rag.scope import load_scope  # noqa: E402
from protocol_quality.scoring import resolve_band, score_criteria  # noqa: E402
from scripts.eval_compare import (  # noqa: E402
    META_FIELDS,
    SECTION_FIELDS,
    cell,
    parse_defects,
    parse_statuses,
    to_doc,
)


def find_record(dataset: Path, split: str, row_id: str) -> dict[str, str]:
    sheet = load_workbook(dataset, data_only=True, read_only=True)["Датасет"]
    rows = sheet.iter_rows(values_only=True)
    header = [cell(value) for value in next(rows)]
    for row in rows:
        record = {header[i]: cell(value) for i, value in enumerate(row)}
        if record.get("split") == split and record.get("№") == row_id:
            return record
    raise LookupError(f"Строка №{row_id} split={split} не найдена в {dataset}")


class TracingClient:
    """Сохраняет именно сырой ответ generate до JSON parsing/salvage."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.model = getattr(inner, "model", None)
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt: str, **kwargs: Any) -> tuple[str, float]:
        started = time.perf_counter()
        try:
            raw, ms = self.inner.generate(prompt, **kwargs)
        except Exception as exc:
            self.calls.append(
                {
                    "kind": "generate",
                    "prompt": prompt,
                    "kwargs": kwargs,
                    "error": f"{type(exc).__name__}: {exc}",
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                }
            )
            raise
        self.calls.append(
            {
                "kind": "generate",
                "prompt": prompt,
                "kwargs": kwargs,
                "raw_response": raw,
                "elapsed_ms": ms,
            }
        )
        return raw, ms

    def json(
        self, prompt: str, schema: dict[str, Any], **kwargs: Any
    ) -> tuple[Any, float]:
        started = time.perf_counter()
        try:
            raw, ms = self.inner.generate(prompt, fmt=schema, **kwargs)
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = llm_client._salvage_truncated(raw)
                if parsed is None:
                    raise
        except Exception as exc:
            self.calls.append(
                {
                    "kind": "json",
                    "prompt": prompt,
                    "schema": schema,
                    "kwargs": kwargs,
                    "error": f"{type(exc).__name__}: {exc}",
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                }
            )
            raise
        self.calls.append(
            {
                "kind": "json",
                "prompt": prompt,
                "schema": schema,
                "kwargs": kwargs,
                "raw_response": raw,
                "parsed_response": parsed,
                "elapsed_ms": ms,
            }
        )
        return parsed, ms

    def embed(self, inputs: Any, **kwargs: Any) -> list[list[float]]:
        vectors = self.inner.embed(inputs, **kwargs)
        items = [inputs] if isinstance(inputs, str) else list(inputs)
        self.calls.append(
            {
                "kind": "embed",
                "inputs": items,
                "kwargs": kwargs,
                "vectors": len(vectors),
                "dimension": len(vectors[0]) if vectors else 0,
            }
        )
        return vectors


def defect_dict(defect: Any) -> dict[str, Any]:
    return defect.to_dict() if hasattr(defect, "to_dict") else vars(defect)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-id", default="182")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--dataset", type=Path, default=REPO_ROOT / "data/dataset/dataset.xlsx"
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=REPO_ROOT / "data/knowledge/index_semantic_train",
    )
    parser.add_argument("--scope", default="train_defects")
    parser.add_argument("--model", default=llm_client.DEFAULT_HEAVY_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    os.environ["BEGOOD_DEFECT_SCOPE"] = args.scope
    os.environ["BEGOOD_RAG_INDEX_DIR"] = str(args.index.resolve())
    os.environ.setdefault("BEGOOD_LLM_PROVIDER", "ollama")
    os.environ.setdefault("BEGOOD_EMBED_PROVIDER", "ollama")

    record = find_record(args.dataset, args.split, args.row_id)
    protocol = to_doc(record)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dictionary = load_dictionary(REPO_ROOT / "data/dictionary.json")
    scope = load_scope(dictionary, args.scope)

    # Сохраняем retrieval отдельно от prompt, чтобы были видны отфильтрованные chunks.
    planner = QueryPlanner(scope)
    bundle = planner.plan(
        "D02",
        values=protocol.values,
        clinical_query=(
            "критерии установления диагноза гастрит дуоденит обоснование "
            "морфологический гистология биопсия helicobacter pylori"
        ),
    )
    retriever = Retriever(load_index(args.index))
    retrieval_hits = retriever.retrieve(
        bundle.clinical_query,
        doc_types=bundle.filters.doc_types,
        population=bundle.filters.population,
        section_kind=bundle.filters.section_kinds,
        chunk_types=bundle.expected_chunk_types,
        expected_chunk_types=bundle.expected_chunk_types,
        defect_scope=bundle.defect_scope,
        defect_code="D02",
        k=8,
    )
    pack = pack_evidence("D02", args.scope, retrieval_hits)

    light = LightCoreEngine()
    heavy = RagHeavyEngine(model=args.model)
    started = time.perf_counter()
    with llm_client.session(
        models=[llm_client.embed_model(), args.model], model=args.model
    ) as inner:
        client = TracingClient(inner)
        light_defects = light.analyze(protocol, dictionary)
        heavy_defects = heavy.analyze_with_client(protocol, dictionary, client)
    elapsed = time.perf_counter() - started

    all_defects = [*light_defects, *heavy_defects]
    unique = {defect.code: defect for defect in all_defects}
    by_label = {defect.label: defect.code for defect in dictionary.defects}
    by_code = {defect.code: defect for defect in dictionary.defects}
    expected_labels = parse_defects(record.get("Дефекты (эталон)", ""))
    expected_codes = {by_label[label] for label in expected_labels if label in by_label}
    predicted_codes = set(unique)
    tp = predicted_codes & expected_codes
    fp = predicted_codes - expected_codes
    fn = expected_codes - predicted_codes
    precision = len(tp) / len(predicted_codes) if predicted_codes else 0.0
    recall = len(tp) / len(expected_codes) if expected_codes else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    criteria = score_criteria(unique.values(), dictionary)
    predicted_score = sum(item.earned for item in criteria)
    predicted_band_id = resolve_band(predicted_score, dictionary)
    predicted_band = next(
        band.label for band in dictionary.bands if band.id == predicted_band_id
    )
    true_statuses = parse_statuses(record.get("Статусы (эталон)", ""))
    status_hits = sum(
        item.status == true_statuses.get(item.label)
        for item in criteria
        if item.label in true_statuses
    )
    status_total = sum(item.label in true_statuses for item in criteria)
    true_score = int(float(record["Балл СКК"]))

    trace = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "row_id": args.row_id,
            "split": args.split,
            "dataset": str(args.dataset.resolve().relative_to(REPO_ROOT)),
            "scope": args.scope,
            "index": str(args.index.resolve().relative_to(REPO_ROOT)),
            "llm_provider": llm_client.llm_provider(),
            "embed_provider": llm_client.embed_provider(),
            "model": args.model,
            "elapsed_seconds": round(elapsed, 3),
        },
        "dataset_record": record,
        "protocol": protocol.to_dict(),
        "query_bundle": {
            "defect_code": bundle.defect_code,
            "defect_scope": bundle.defect_scope,
            "status": bundle.status,
            "route": bundle.route,
            "clinical_query": bundle.clinical_query,
            "keyword_query": bundle.keyword_query,
            "filters": {
                "doc_types": bundle.filters.doc_types,
                "population": bundle.filters.population,
                "section_kinds": bundle.filters.section_kinds,
                "drugs": bundle.filters.drugs,
            },
            "expected_chunk_types": bundle.expected_chunk_types,
        },
        "retrieval": [
            {
                "id": hit.chunk.id,
                "score": hit.score,
                "dense_rank": hit.dense_rank,
                "sparse_rank": hit.sparse_rank,
                "exact_rank": hit.exact_rank,
                "chunk": hit.chunk.to_dict(),
            }
            for hit in retrieval_hits
        ],
        "evidence_pack": {
            "ids": pack.evidence_ids,
            "rendered": pack.render(),
        },
        "model_calls": client.calls,
        "findings": {
            "light": [defect_dict(defect) for defect in light_defects],
            "heavy": [defect_dict(defect) for defect in heavy_defects],
            "unique_codes": sorted(unique),
        },
        "metrics": {
            "expected_codes": sorted(expected_codes),
            "predicted_codes": sorted(predicted_codes),
            "tp_codes": sorted(tp),
            "fp_codes": sorted(fp),
            "fn_codes": sorted(fn),
            "tp": len(tp),
            "fp": len(fp),
            "fn": len(fn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "status_accuracy": status_hits / status_total if status_total else 0.0,
            "status_hits": status_hits,
            "status_total": status_total,
            "true_score": true_score,
            "predicted_score": predicted_score,
            "absolute_score_error": abs(predicted_score - true_score),
            "true_band": record.get("Оценка СКК"),
            "predicted_band": predicted_band,
            "band_correct": predicted_band == record.get("Оценка СКК"),
            "predicted_labels": [
                by_code[code].label for code in sorted(predicted_codes) if code in by_code
            ],
        },
        "criteria": [
            {
                **item.to_dict(),
                "true_status": true_statuses.get(item.label),
                "status_correct": item.status == true_statuses.get(item.label),
            }
            for item in criteria
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(
        json.dumps(
            {
                "trace": str(args.out),
                "model_calls": len(client.calls),
                **trace["metrics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
