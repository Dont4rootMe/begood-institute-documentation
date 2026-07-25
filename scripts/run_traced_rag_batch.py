"""Равномерно выбрать train-примеры и прогнать их с полными RAG/LLM traces."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from protocol_quality.heavy import llm_client  # noqa: E402
from scripts import run_traced_rag_example as one  # noqa: E402

CLINICAL_FIELDS = (
    "Жалобы",
    "Анамнез текущего заболевания",
    "Осмотр",
    "Основной диагноз",
    "Лабораторные исследования",
    "Инструментальные исследования",
    "Лекарственные средства",
)


def _cell(value: object) -> str:
    return "" if value is None else str(value).strip()


def select_uniform(
    dataset: Path,
    *,
    split: str,
    count: int,
    max_empty: int,
    source: str | None = None,
) -> list[dict[str, Any]]:
    sheet = load_workbook(dataset, data_only=True, read_only=True)["Датасет"]
    rows = sheet.iter_rows(values_only=True)
    header = [_cell(value) for value in next(rows)]
    by_name = {name: index for index, name in enumerate(header)}
    candidates: list[dict[str, Any]] = []
    for row in rows:
        if _cell(row[by_name["split"]]) != split:
            continue
        if source and _cell(row[by_name["Источник"]]) != source:
            continue
        try:
            score = int(float(row[by_name["Балл СКК"]]))
        except (TypeError, ValueError):
            continue
        empty = sum(not _cell(row[by_name[field]]) for field in CLINICAL_FIELDS)
        candidates.append(
            {
                "row_id": _cell(row[by_name["№"]]),
                "score": score,
                "band": _cell(row[by_name["Оценка СКК"]]),
                "empty_fields": empty,
                "source": _cell(row[by_name["Источник"]]),
            }
        )
    eligible = [row for row in candidates if row["empty_fields"] <= max_empty]
    if len(eligible) < count:
        raise RuntimeError(
            f"Только {len(eligible)} строк имеют <= {max_empty} пустых полей"
        )
    low = min(row["score"] for row in candidates)
    high = max(row["score"] for row in candidates)
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for index in range(count):
        target = low + (high - low) * index / max(count - 1, 1)
        row = min(
            (item for item in eligible if item["row_id"] not in used),
            key=lambda item: (
                abs(item["score"] - target),
                item["empty_fields"],
                int(item["row_id"]),
            ),
        )
        used.add(row["row_id"])
        selected.append({**row, "target_score": round(target, 3)})
    return selected


class _ReusedSession:
    def __init__(self, client: Any) -> None:
        self.client = client

    def __enter__(self) -> Any:
        return self.client

    def __exit__(self, *_exc: object) -> None:
        return None


def aggregate(traces: list[dict[str, Any]], selection: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(trace["metrics"]["tp"] for trace in traces)
    fp = sum(trace["metrics"]["fp"] for trace in traces)
    fn = sum(trace["metrics"]["fn"] for trace in traces)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    status_hits = sum(trace["metrics"]["status_hits"] for trace in traces)
    status_total = sum(trace["metrics"]["status_total"] for trace in traces)

    per_code: dict[str, Counter[str]] = {}
    chunk_types: Counter[str] = Counter()
    section_kinds: Counter[str] = Counter()
    documents: Counter[str] = Counter()
    top_chunks: Counter[str] = Counter()
    judge_decisions: Counter[str] = Counter()
    chosen_evidence: Counter[str] = Counter()
    generic_calls: Counter[str] = Counter()
    grounded_calls: Counter[str] = Counter()
    grounding_blocks: Counter[str] = Counter()
    grounding_samples: dict[str, str] = {}
    d02_confusion: Counter[str] = Counter()
    total_model_ms = 0.0
    for trace in traces:
        expected_d02 = "D02" in trace["metrics"]["expected_codes"]
        predicted_d02 = "D02" in trace["metrics"]["predicted_codes"]
        d02_confusion[
            "tp"
            if expected_d02 and predicted_d02
            else "fp"
            if predicted_d02
            else "fn"
            if expected_d02
            else "tn"
        ] += 1
        for code in trace["metrics"]["tp_codes"]:
            per_code.setdefault(code, Counter())["tp"] += 1
        for code in trace["metrics"]["fp_codes"]:
            per_code.setdefault(code, Counter())["fp"] += 1
        for code in trace["metrics"]["fn_codes"]:
            per_code.setdefault(code, Counter())["fn"] += 1
        for hit in trace["retrieval"]:
            chunk = hit["chunk"]
            chunk_types[chunk["chunk_type"]] += 1
            section_kinds[chunk["section_kind"]] += 1
            documents[chunk["doc_id"]] += 1
            top_chunks[hit["id"]] += 1
        for call in trace["model_calls"]:
            total_model_ms += float(call.get("elapsed_ms") or 0)
            prompt = call.get("prompt") or ""
            parsed = call.get("parsed_response")
            if "CANDIDATE DEFECT: D02" in prompt and isinstance(parsed, dict):
                judge_decisions[str(parsed.get("decision") or "invalid")] += 1
                for evidence_id in parsed.get("evidence_ids") or ():
                    chosen_evidence[str(evidence_id)] += 1
                continue
            match = re.search(r"^КРИТЕРИЙ: (.+)$", prompt, re.MULTILINE)
            criterion = match.group(1) if match else "unknown"
            generic_calls[criterion] += 1
            marker = (
                "ФРАГМЕНТ КЛИНИЧЕСКИХ РЕКОМЕНДАЦИЙ "
                "(основание для оценки, не проверяется):\n"
            )
            if marker in prompt:
                block = prompt.split(marker, 1)[1].split(
                    "\n\nПРОВЕРЯЕМЫЙ РАЗДЕЛ:", 1
                )[0]
                grounded_calls[criterion] += 1
                digest = hashlib.sha1(block.encode("utf-8")).hexdigest()[:10]
                key = f"{criterion}|{digest}"
                grounding_blocks[key] += 1
                grounding_samples.setdefault(key, block)

    per_rows = []
    by_id = {item["row_id"]: item for item in selection}
    for trace in traces:
        metrics = trace["metrics"]
        row_id = trace["configuration"]["row_id"]
        per_rows.append(
            {
                **by_id[row_id],
                "model_calls": len(trace["model_calls"]),
                "elapsed_seconds": trace["configuration"]["elapsed_seconds"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "status_accuracy": metrics["status_accuracy"],
                "true_score": metrics["true_score"],
                "predicted_score": metrics["predicted_score"],
                "absolute_score_error": metrics["absolute_score_error"],
                "band_correct": metrics["band_correct"],
                "tp_codes": metrics["tp_codes"],
                "fp_codes": metrics["fp_codes"],
                "fn_codes": metrics["fn_codes"],
            }
        )

    by_band: dict[str, dict[str, Any]] = {}
    for band in sorted({row["band"] for row in per_rows}):
        rows = [row for row in per_rows if row["band"] == band]
        band_tp = sum(row["tp"] for row in rows)
        band_fp = sum(row["fp"] for row in rows)
        band_fn = sum(row["fn"] for row in rows)
        band_precision = band_tp / (band_tp + band_fp) if band_tp + band_fp else 0.0
        band_recall = band_tp / (band_tp + band_fn) if band_tp + band_fn else 0.0
        band_f1 = (
            2 * band_precision * band_recall / (band_precision + band_recall)
            if band_precision + band_recall
            else 0.0
        )
        by_band[band] = {
            "examples": len(rows),
            "scores": [row["score"] for row in rows],
            "tp": band_tp,
            "fp": band_fp,
            "fn": band_fn,
            "micro_precision": band_precision,
            "micro_recall": band_recall,
            "micro_f1": band_f1,
            "score_mae": sum(row["absolute_score_error"] for row in rows) / len(rows),
            "band_accuracy": sum(row["band_correct"] for row in rows) / len(rows),
            "status_accuracy": sum(row["status_accuracy"] for row in rows) / len(rows),
        }

    return {
        "selection": selection,
        "aggregate_metrics": {
            "examples": len(traces),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "micro_precision": precision,
            "micro_recall": recall,
            "micro_f1": f1,
            "macro_precision": sum(row["precision"] for row in per_rows) / len(per_rows),
            "macro_recall": sum(row["recall"] for row in per_rows) / len(per_rows),
            "macro_f1": sum(row["f1"] for row in per_rows) / len(per_rows),
            "status_accuracy": status_hits / status_total if status_total else 0.0,
            "status_hits": status_hits,
            "status_total": status_total,
            "score_mae": sum(row["absolute_score_error"] for row in per_rows) / len(per_rows),
            "band_accuracy": sum(row["band_correct"] for row in per_rows) / len(per_rows),
            "total_model_seconds": total_model_ms / 1000,
        },
        "per_rows": per_rows,
        "by_band": by_band,
        "per_code": {
            code: dict(counts) for code, counts in sorted(per_code.items())
        },
        "rag": {
            "retrieval_hits": sum(chunk_types.values()),
            "chunk_types": dict(chunk_types.most_common()),
            "section_kinds": dict(section_kinds.most_common()),
            "documents": dict(documents.most_common()),
            "top_chunks": dict(top_chunks.most_common(20)),
            "d02_judge_decisions": dict(judge_decisions),
            "d02_confusion": dict(d02_confusion),
            "selected_evidence_ids": dict(chosen_evidence.most_common()),
            "generic_calls": dict(generic_calls),
            "grounded_calls": dict(grounded_calls),
            "grounding_blocks": {
                key: {
                    "count": count,
                    "text": grounding_samples[key],
                }
                for key, count in grounding_blocks.items()
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=REPO_ROOT / "data/dataset/dataset.xlsx"
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--max-empty", type=int, default=1)
    parser.add_argument("--scope", default="train_defects")
    parser.add_argument(
        "--source",
        help="если задано, выбирать только строки с этим значением колонки Источник",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=REPO_ROOT / "data/knowledge/index_semantic_train",
    )
    parser.add_argument("--model", default=llm_client.DEFAULT_HEAVY_MODEL)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT
        / "docs/rag_traces"
        / f"batch_10_uniform_{date.today().isoformat()}",
    )
    args = parser.parse_args()
    selection = select_uniform(
        args.dataset,
        split=args.split,
        count=args.count,
        max_empty=args.max_empty,
        source=args.source,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    print("Выбраны:", [(row["row_id"], row["score"], row["empty_fields"]) for row in selection])

    original_session = one.llm_client.session
    original_argv = list(sys.argv)
    trace_paths: list[Path] = []
    try:
        with original_session(
            models=[llm_client.embed_model(), args.model], model=args.model
        ) as shared_client:
            one.llm_client.session = lambda *_args, **_kwargs: _ReusedSession(shared_client)
            for number, row in enumerate(selection, 1):
                trace_path = args.out_dir / f"train_{row['row_id']}.json"
                sys.argv = [
                    "run_traced_rag_example.py",
                    "--row-id",
                    row["row_id"],
                    "--split",
                    args.split,
                    "--dataset",
                    str(args.dataset),
                    "--index",
                    str(args.index),
                    "--scope",
                    args.scope,
                    "--model",
                    args.model,
                    "--out",
                    str(trace_path),
                ]
                captured = io.StringIO()
                with contextlib.redirect_stdout(captured):
                    code = one.main()
                if code:
                    raise RuntimeError(f"Прогон {row['row_id']} завершился с кодом {code}")
                trace_paths.append(trace_path)
                summary = json.loads(captured.getvalue())
                print(
                    f"[{number}/{len(selection)}] row={row['row_id']} "
                    f"score={row['score']} F1={summary['f1']:.3f} "
                    f"TP/FP/FN={summary['tp']}/{summary['fp']}/{summary['fn']} "
                    f"{summary['trace']}",
                    flush=True,
                )
    finally:
        one.llm_client.session = original_session
        sys.argv = original_argv

    traces = [json.loads(path.read_text("utf-8")) for path in trace_paths]
    summary = aggregate(traces, selection)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    print(json.dumps(summary["aggregate_metrics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
