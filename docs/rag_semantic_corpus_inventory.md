# Semantic RAG corpus inventory

Дата: 2026-07-25.

Канонический промежуточный слой хранится в
`data/knowledge/semantic_chunks.jsonl`. PDF-ingest добавляет очищенные source passages,
атомарные строки стандарта и секции ГРЛС с `section_kind`, страницами, population и
defect scopes.

Текущие seed-индексы собраны командой `scripts/build_semantic_rag_index.py
--sparse-only --facts-only`. Они нужны для воспроизводимого CI/smoke без Ollama и не
являются финальным dense benchmark:

| Scope | Chunks | semantic_fact | defect_evidence | out_of_scope |
| --- | ---: | ---: | ---: | ---: |
| train_defects | 3 | 2 | 1 | 0 |
| full_defects | 5 | 2 | 3 | 0 |

Для полного корпуса команда запускается без `--facts-only`; без `--sparse-only` она
добавляет локальные dense embeddings `bge-m3`.
