# Semantic RAG corpus inventory

Дата: 2026-07-25.

Канонический промежуточный слой хранится в
`data/knowledge/semantic_chunks.jsonl`. PDF-ingest добавляет очищенные source passages,
атомарные строки стандарта и секции ГРЛС с `section_kind`, страницами, population и
defect scopes.

Оба индекса пересобраны из всего доступного PDF/OCR-корпуса в sparse-режиме и
воспроизводимы без LLM:

| Scope | Chunks | source | drug | standard | facts/evidence | out_of_scope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train_defects | 930 | 870 | 37 | 20 | 3 | 0 |
| full_defects | 1351 | 870 | 456 | 20 | 5 | 0 |

Без `--sparse-only` сборщик добавляет локальные dense embeddings `bge-m3`.
