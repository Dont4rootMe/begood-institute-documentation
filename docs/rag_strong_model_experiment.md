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
собраны в sparse-only режиме; train-индекс пересобран из полного OCR/PDF-корпуса, но
dense embeddings в этом прогоне отключены.

Решение GO/PARTIAL/NO-GO до измерения четырёх конфигураций не принимается.

## Измеренный single-example прогон

Прогон выполнен 2026-07-25 на строке train №182 — это самый низко оценённый
train-пример с заполненным основным диагнозом:

- истинная оценка: 16/100, `плохой`;
- модель: локальная `qwen3.5:9b` через Ollama, не удалённая Qwen 35B;
- scope: `train_defects`;
- индекс: `index_semantic_train`, 930 чанков, sparse BM25 + exact anchors;
- полный runtime: 49,411 с;
- модельных вызовов: 4, суммарное model latency 48,083 с.

Ниже фактические метрики только этого примера. Это не оценка качества на всём train:

| Метрика | Значение |
| --- | ---: |
| TP / FP / FN | 3 / 2 / 3 |
| Precision | 0,600 |
| Recall | 0,500 |
| F1 | 0,545 |
| Точность статусов критериев | 3/7 = 0,429 |
| Истинный / предсказанный балл | 16 / 48 |
| Абсолютная ошибка балла | 32 |
| Уровень качества | `плохой` / `плохой`, совпал |

Совпали D11, D34, D61. Ложноположительные: D42, D46. Пропущены: D02, D52, D57.

Semantic judge по D02 вернул `suppress` с высокой уверенностью. Он сослался на
эндоскопическое заключение в анамнезе и объяснил, что имеющиеся данные частично
поддерживают диагноз, а при неоднозначности политика требует suppress. Это соответствует
осторожной product policy, но расходится с синтетической эталонной меткой D02 и поэтому
считается FN в метриках.

Полный protocol context, query bundle, восемь retrieval hits, evidence pack, JSON
schemas, все сырые ответы модели, findings и расчёт метрик сохранены в
`docs/rag_traces/train_182_qwen35_9b_semantic.json`. Человекочитаемый разбор:
`docs/rag_traces/train_182_qwen35_9b_semantic.md`.

## Равномерная выборка из 10 примеров

Дополнительно выполнены 10 прогонов по равномерной сетке истинных баллов
`16, 24, 34, 44, 53, 62, 72, 81, 94, 100`. В каждой строке пусто не более одного из
семи клинических полей.

Фактические метрики:

| Метрика | Значение |
| --- | ---: |
| TP / FP / FN | 13 / 15 / 24 |
| Micro P / R / F1 | 0,464 / 0,351 / 0,400 |
| Macro P / R / F1 | 0,533 / 0,360 / 0,349 |
| Точность статусов | 39/70 = 0,557 |
| MAE балла | 19,7 |
| Точность уровня качества | 6/10 = 0,600 |

На чистом протоколе 100/100 выпущен ложный D60. D02 judge дал 9 `suppress`, обеспечив
0 FP, но пропустив оба эталонных D02. Generic grounding повторял один и тот же блок для
каждого критерия и местами поднимал оглавление/список сокращений вместо клинического
passage.

Полный разбор и ссылки на 10 raw traces:
`docs/rag_traces/batch_10_uniform_2026-07-25/analysis.md`.

Диагностический verdict для текущей конфигурации `local 9B + sparse semantic RAG`:
`NO-GO`. Verdict по общей гипотезе strong model + semantic RAG остаётся `PARTIAL` до
исправления routing/grounding и честного прогона Qwen 35B + dense index.
