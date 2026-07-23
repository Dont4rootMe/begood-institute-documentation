"""Плотный канал: bge-m3 через Ollama, обёрнутый в numpy.

Тонкий слой над `llm_client.Client.embed`: батчирует, нормирует векторы к единичной длине
(тогда косинус — это обычное скалярное произведение, и ретрив считает его матрично одним
`V @ q`) и возвращает `np.ndarray[float32]`.

Клиент передаётся снаружи: сборка индекса и ретрив работают внутри одной `llm.session`,
и поднимать сервер на каждый батч нельзя. Если клиент не передан — берётся дефолтный, в
расчёте на уже поднятый сервер.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

#: bge-m3 отдаёт 1024-мерный вектор.
EMBED_DIM = 1024

#: Сколько текстов слать в Ollama за один запрос. Эмпирически безопасный размер: больше
#: — риск таймаута на длинных чанках, меньше — лишние round-trip'ы.
DEFAULT_BATCH = 32


def _client(client: Any | None) -> Any:
    if client is not None:
        return client
    from protocol_quality.heavy import llm_client

    return llm_client.Client()


def embed_texts(
    texts: Sequence[str],
    *,
    client: Any | None = None,
    batch: int = DEFAULT_BATCH,
) -> np.ndarray:
    """Векторизовать тексты → нормированная матрица `[len(texts), EMBED_DIM]`.

    Порядок строк ровно соответствует порядку `texts` — по нему чанки стыкуются с
    метаданными и BM25.
    """
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)

    cli = _client(client)
    rows: list[list[float]] = []
    for start in range(0, len(texts), batch):
        rows.extend(cli.embed(list(texts[start : start + batch])))
    matrix = np.asarray(rows, dtype=np.float32)
    return normalize(matrix)


def embed_query(text: str, *, client: Any | None = None) -> np.ndarray:
    """Вектор одного запроса — нормированный `[EMBED_DIM]`."""
    vec = _client(client).embed(text)[0]
    return normalize(np.asarray([vec], dtype=np.float32))[0]


def normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-нормировка по строкам. Нулевую строку оставляем нулевой (не делим на ноль)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


__all__ = ["EMBED_DIM", "embed_query", "embed_texts", "normalize"]
