"""Посчитать hit@3/noise@5/wrong_population/out_of_scope semantic retrieval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from protocol_quality.rag.index import load  # noqa: E402
from protocol_quality.rag.retrieve import Retriever  # noqa: E402


def records(path: Path, scope: str) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text("utf-8").splitlines()
        if line.strip() and json.loads(line).get("scope") == scope
    ]


def evaluate(index_dir: Path, gold_file: Path, scope: str) -> dict[str, object]:
    retriever = Retriever(load(index_dir))
    rows = records(gold_file, scope)
    hit3 = noise5 = wrong_population5 = out_of_scope5 = 0
    details: list[dict[str, object]] = []
    for row in rows:
        hits = retriever.retrieve(
            row["query"],
            k=5,
            doc_types=row.get("doc_types"),
            population=row.get("population"),
            section_kind=row.get("section_kinds"),
            chunk_types=row.get("chunk_types"),
            expected_chunk_types=row.get("chunk_types"),
            defect_scope=scope,
            defect_code=row.get("defect_code"),
        )
        ids = [hit.chunk.id for hit in hits]
        expected = set(row.get("expected_ids") or ())
        is_hit = bool(expected & set(ids[:3]))
        hit3 += int(is_hit)
        noise5 += sum(int(hit.chunk.is_noise) for hit in hits[:5])
        wrong_population5 += sum(
            int(
                row.get("population")
                and hit.chunk.population not in (row["population"], "any")
            )
            for hit in hits[:5]
        )
        out_of_scope5 += sum(
            int(scope not in hit.chunk.defect_scopes) for hit in hits[:5]
        )
        details.append(
            {
                "id": row["id"],
                "hit_at_3": is_hit,
                "expected_ids": sorted(expected),
                "retrieved_ids": ids,
            }
        )
    total = len(rows)
    return {
        "scope": scope,
        "queries": total,
        "hit_at_3": hit3 / total if total else 0.0,
        "noise_at_5": noise5,
        "wrong_population_at_5": wrong_population5,
        "out_of_scope_at_5": out_of_scope5,
        "details": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--scope", choices=("train_defects", "full_defects"), required=True)
    parser.add_argument(
        "--gold",
        type=Path,
        default=REPO_ROOT / "data/knowledge/rag_eval/gold_queries.jsonl",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate(args.index, args.gold, args.scope)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, "utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
