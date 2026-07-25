# Semantic retrieval benchmark

Дата: 2026-07-25.

Текущий smoke измеряет versioned semantic fact/evidence cards в BM25 + exact-anchor
режиме. Это проверка контрактов scope и метаданных; финальный benchmark полного
PDF/OCR+dense корпуса выполняется тем же скриптом после сборки без `--facts-only` и
`--sparse-only`.

| Scope | Queries | hit@3 | noise@5 | wrong_population@5 | out_of_scope@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train_defects | 4 | 1.00 | 0 | 0 | 0 |
| full_defects | 5 | 1.00 | 0 | 0 | 0 |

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
