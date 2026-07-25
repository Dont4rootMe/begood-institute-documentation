# Semantic RAG corpus inventory

Дата: 2026-07-25.

Канонический промежуточный слой хранится в
`data/knowledge/semantic_chunks.jsonl`. PDF-ingest добавляет очищенные source passages,
атомарные строки стандарта и секции ГРЛС с `section_kind`, страницами, population и
defect scopes.

Train-индекс пересобран из всего доступного PDF/OCR-корпуса в sparse-режиме. Full-index
пока оставлен компактным seed smoke. Оба варианта воспроизводимы без LLM:

| Scope | Chunks | source | drug | standard | facts/evidence | out_of_scope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train_defects | 930 | 870 | 37 | 20 | 3 | 0 |
| full_defects, seed | 5 | 0 | 0 | 0 | 5 | 0 |

Для полного корпуса команда запускается без `--facts-only`; без `--sparse-only` она
добавляет локальные dense embeddings `bge-m3`.
