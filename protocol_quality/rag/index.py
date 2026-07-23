"""Сборка и загрузка индекса. Один каталог, четыре файла, манифест для инвалидации.

Индекс лежит в `data/knowledge/index/` (в .gitignore — это производное от корпуса):

    vectors.npy    [N, 1024] float32, нормированные, строка i ↔ чанк i
    meta.jsonl     N строк, чанк i по одной на строку
    bm25.json      сырые токены документов + параметры k1/b
    manifest.json  хэши исходных PDF + параметры → пересборка при изменении

## Почему манифест, а не «собрать один раз»

Корпус ГРЛС растёт («файлов будет больше»). Добавили инструкцию — хэши разошлись —
индекс пересобирается сам при следующем `ensure()`. Никаких ручных «не забудь
переиндексировать»: забудут, и детект молча поедет на старом корпусе.

Сборка требует поднятого Ollama (эмбеддинги). Загрузка — нет: готовый индекс читается с
диска без сети, поэтому лёгкие потребители могут проверять «свеж ли индекс» без сервера.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from protocol_quality.rag import embeddings, ingest
from protocol_quality.rag.bm25 import BM25
from protocol_quality.rag.schema import Chunk

INDEX_DIR = ingest.KNOWLEDGE_DIR / "index"

VECTORS_FILE = "vectors.npy"
META_FILE = "meta.jsonl"
BM25_FILE = "bm25.json"
MANIFEST_FILE = "manifest.json"

MANIFEST_SCHEMA = 1


@dataclass(frozen=True, slots=True)
class Index:
    """Загруженный индекс: матрица векторов, чанки, разреженный поиск — по позиции едины."""

    vectors: np.ndarray
    chunks: list[Chunk]
    bm25: BM25

    def __len__(self) -> int:
        return len(self.chunks)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(knowledge_dir: Path | None = None) -> dict[str, Any]:
    """Отпечаток корпуса и параметров сборки. Расхождение = повод пересобрать."""
    root = knowledge_dir or ingest.KNOWLEDGE_DIR
    files = {
        str(path.relative_to(root)): _sha256(path)
        for path in ingest.source_files(root)
    }
    return {
        "schema": MANIFEST_SCHEMA,
        "embed_model": _embed_model_name(),
        "window": [ingest.WINDOW_CHARS, ingest.WINDOW_OVERLAP],
        "files": files,
    }


def _embed_model_name() -> str:
    from protocol_quality.heavy import llm_client

    return llm_client.embed_model()


def _comparable(manifest: dict[str, Any]) -> dict[str, Any]:
    """Часть манифеста, по которой решается свежесть (без счётчиков и размерностей)."""
    return {k: manifest[k] for k in ("schema", "embed_model", "window", "files")}


def is_current(index_dir: Path = INDEX_DIR, knowledge_dir: Path | None = None) -> bool:
    """Есть ли на диске индекс, собранный ровно под текущий корпус и параметры."""
    manifest_path = index_dir / MANIFEST_FILE
    if not manifest_path.exists():
        return False
    if not all((index_dir / name).exists() for name in (VECTORS_FILE, META_FILE, BM25_FILE)):
        return False
    try:
        stored = json.loads(manifest_path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return _comparable(stored) == _comparable(build_manifest(knowledge_dir))


def build(
    *,
    client: Any | None = None,
    knowledge_dir: Path | None = None,
    index_dir: Path = INDEX_DIR,
) -> Index:
    """Прогнать корпус целиком и записать индекс на диск. Требует поднятого Ollama.

    `client` — уже открытый клиент `llm.session` (эмбеддер). Если не передан, сессия
    поднимается здесь, но для прогонов по многим запросам эффективнее открыть её снаружи
    один раз и передать сюда.
    """
    chunks = ingest.ingest_all(knowledge_dir)
    texts = [c.text for c in chunks]

    if client is None:
        from protocol_quality.heavy import llm_client

        with llm_client.session(models=[llm_client.embed_model()]) as opened:
            vectors = embeddings.embed_texts(texts, client=opened)
    else:
        vectors = embeddings.embed_texts(texts, client=client)

    bm25 = BM25([_tokens(c.text) for c in chunks])

    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / VECTORS_FILE, vectors)
    with (index_dir / META_FILE).open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    (index_dir / BM25_FILE).write_text(
        json.dumps(bm25.to_dict(), ensure_ascii=False), "utf-8"
    )
    manifest = build_manifest(knowledge_dir)
    manifest.update({"n_chunks": len(chunks), "dim": int(vectors.shape[1]) if len(vectors) else 0})
    (index_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), "utf-8"
    )

    return Index(vectors=vectors, chunks=chunks, bm25=bm25)


def _tokens(text: str) -> list[str]:
    from protocol_quality.rag.bm25 import tokenize

    return tokenize(text)


def load(index_dir: Path = INDEX_DIR) -> Index:
    """Прочитать готовый индекс с диска. Сеть не нужна."""
    vectors = np.load(index_dir / VECTORS_FILE)
    chunks = [
        Chunk.from_dict(json.loads(line))
        for line in (index_dir / META_FILE).read_text("utf-8").splitlines()
        if line.strip()
    ]
    bm25 = BM25.from_dict(json.loads((index_dir / BM25_FILE).read_text("utf-8")))
    return Index(vectors=vectors, chunks=chunks, bm25=bm25)


def ensure(
    *,
    client: Any | None = None,
    index_dir: Path = INDEX_DIR,
    knowledge_dir: Path | None = None,
) -> Index:
    """Загрузить индекс, пересобрав его, если корпус изменился."""
    if is_current(index_dir, knowledge_dir):
        return load(index_dir)
    return build(client=client, knowledge_dir=knowledge_dir, index_dir=index_dir)


__all__ = [
    "INDEX_DIR",
    "Index",
    "build",
    "build_manifest",
    "ensure",
    "is_current",
    "load",
]
