"""RAG над клиническим корпусом: инфраструктура и детекторы модулей 3–4.

Пакет реализует план из `protocol_quality/rag/README.md`. Разделение по МЕТОДУ, а не по
критерию:

  * инфраструктура — `schema` (чанк), `ingest` (PDF→чанки), `embeddings` (bge-m3),
    `bm25` (свой разреженный поиск), `index` (сборка/загрузка), `retrieve` (гибрид RRF);
  * детекторы — `standard_rules` (модуль 1, детерминированный), `cr_rules` (модуль 2,
    детерминированный), `grls_rag` (модуль 3, RAG по инструкциям), `clinical_rag`
    (модуль 4, RAG + LLM-судья).

Детерминированные модули 1–2 живут на ЛЁГКОМ уровне (быстрые, объяснимые). RAG-модули
3–4 — на ТЯЖЁЛОМ (по кнопке «Проверить»). И те и другие реализуют интерфейс
`QualityEngine.analyze(protocol, dictionary) -> list[Defect]` и встают в общий реестр
`protocol_quality.registry`.
"""

from __future__ import annotations
