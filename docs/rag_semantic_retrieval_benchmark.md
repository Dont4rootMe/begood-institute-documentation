# Semantic retrieval benchmark

Дата: 2026-07-25.

Оба замера выполнены на полном очищенном PDF/OCR-корпусе в BM25 + exact-anchor режиме:
930 чанков для `train_defects` и 1351 для `full_defects`. Финальный benchmark с dense
`bge-m3` выполняется тем же скриптом после сборки без `--sparse-only`.

| Scope | Queries | hit@3 | noise@5 | wrong_population@5 | out_of_scope@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train_defects, полный sparse corpus | 4 | 1.00 | 0 | 0 | 0 |
| full_defects, полный sparse corpus | 5 | 1.00 | 0 | 0 | 0 |

Команды:

```bash
python scripts/evaluate_semantic_retrieval.py \
  --index data/knowledge/index_semantic_train \
  --scope train_defects

python scripts/evaluate_semantic_retrieval.py \
  --index data/knowledge/index_semantic_full \
  --scope full_defects
```

Gold queries: `data/knowledge/rag_eval/gold_queries.jsonl`.
