# Strong model + semantic RAG experiment

Дата: 2026-07-25.

## Реализованная экспериментальная инфраструктура

- `BEGOOD_LLM_PROVIDER=ollama|vllm` и отдельный
  `BEGOOD_EMBED_PROVIDER=ollama|vllm`;
- OpenAI/vLLM-compatible `/models`, `/chat/completions`, `/embeddings`;
- `BEGOOD_DEFECT_SCOPE=train_defects|full_defects`, применяемый до candidate
  generation и JSON enum;
- semantic chunks, hard metadata/scope filters, dense + BM25 + exact-anchor RRF,
  metadata boosting и evidence packing;
- отдельные manifests `index_semantic_train` и `index_semantic_full`;
- воспроизводимый retrieval benchmark.

## Ограничения текущего прогона

Удалённые `LLM_BASE_URL`, `LLM_API_KEY` и имя Qwen 35B не предоставлены, поэтому
конфигурации B/D и product benchmark A/B/C/D в этой ветке не запускались. Seed-индексы
собраны в sparse-only режиме; полный OCR+dense corpus строится отдельной командой после
подключения Ollama `bge-m3`.

Решение GO/PARTIAL/NO-GO до измерения четырёх конфигураций не принимается.
