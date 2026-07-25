"""Собрать изолированный semantic RAG index для одного defect scope."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from protocol_quality.heavy import llm_client  # noqa: E402
from protocol_quality.rag import index, ingest  # noqa: E402


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("train_defects", "full_defects"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--sparse-only",
        action="store_true",
        help="создать BM25/exact индекс без Ollama; dense можно пересобрать позже",
    )
    parser.add_argument(
        "--facts-only",
        action="store_true",
        help="для CI/smoke: не извлекать PDF, взять только semantic_chunks.jsonl",
    )
    args = parser.parse_args()

    chunks = ingest.ingest_semantic_all(
        args.scope, include_pdf=not args.facts_only
    )
    leaked = [chunk.id for chunk in chunks if args.scope not in chunk.defect_scopes]
    if leaked:
        raise RuntimeError(f"out-of-scope chunks: {leaked[:10]}")

    manifest = {
        "schema": index.MANIFEST_SCHEMA,
        "kind": "semantic",
        "scope": args.scope,
        "source_files": {
            str(path.relative_to(REPO_ROOT)): _hash(path)
            for path in ingest.source_files()
        },
        "semantic_chunks": (
            _hash(ingest.SEMANTIC_CHUNKS_FILE)
            if ingest.SEMANTIC_CHUNKS_FILE.exists()
            else None
        ),
    }
    if args.sparse_only:
        built = index.build_from_chunks(
            chunks,
            index_dir=args.out,
            manifest=manifest,
            sparse_only=True,
        )
    else:
        with llm_client.session(models=[llm_client.embed_model()]) as client:
            built = index.build_from_chunks(
                chunks, client=client, index_dir=args.out, manifest=manifest
            )

    inventory = {
        "scope": args.scope,
        "chunks": len(built),
        "chunk_types": dict(Counter(chunk.chunk_type for chunk in chunks)),
        "doc_types": dict(Counter(chunk.doc_type for chunk in chunks)),
        "populations": dict(Counter(chunk.population for chunk in chunks)),
        "out_of_scope": len(leaked),
    }
    (args.out / "inventory.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    print(json.dumps(inventory, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
