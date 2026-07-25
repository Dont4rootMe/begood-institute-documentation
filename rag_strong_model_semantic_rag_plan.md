# Альтернативный план: сильная модель + semantic RAG

Дата: 2026-07-25.

Этот документ не заменяет `rag_improvement_agent_plan.md`. Это второй план для проверки
другой рабочей гипотезы:

> Возможно, нам не нужна глубокая rulebook-архитектура прямо сейчас. Возможно,
> достаточно подключить более сильную модель на удаленном сервере (`Qwen 35B`) и
> пересобрать RAG так, чтобы он отдавал чистые, семантически богатые и правильно
> отфильтрованные фрагменты.

Цель плана - проверить эту гипотезу честно: отдельно измерить вклад модели, отдельно
вклад нового индекса, и только потом решать, возвращаться ли к более детальной
rule/fact-архитектуре из первого плана.

## 1. Гипотеза

### Формулировка

Если:

- заменить локальную `qwen3.5:9b` на удаленную `Qwen 35B`;
- собрать RAG не из сырых PDF-окон, а из чистых semantic chunks;
- добавить фильтры по типу документа, возрастной популяции, секции и дефекту;
- добавить query expansion, hybrid retrieval, reranking и evidence packing;

то модель сможет намного лучше определять дефекты, потому что будет получать в контекст
именно те клинические факты, которые нужны для конкретного решения.

### Что должно улучшиться

- `D02` / `D10`: обоснованность диагноза.
- `D60`: детализация жалоб.
- `D42` / `D46`: анамнез, предшествующие исследования, эрадикация.
- `D13` / `D18`: противопоказания и взаимодействия.
- `D20` / `D24` / `D26` / `D27` / `D32` / `D33`: дозы, кратность, длительность.
- Общая способность модели не выбирать случайные дефекты из закрытого словаря.

### Что не должно ухудшиться

- Не должен появиться шквал ложных красных дефектов.
- Особенно опасно ложноположить `D02`: "диагноз не обоснован".
- Модель не должна обвинять протокол, если RAG не принес убедительных источников.
- Дети и взрослые не должны смешиваться.

## 2. Что проверяем экспериментально

Нужно сравнить четыре конфигурации.

| Конфигурация | Модель | Индекс | Зачем |
| --- | --- | --- | --- |
| A baseline | локальная `qwen3.5:9b` | текущий индекс | текущая точка отсчета |
| B model-only | удаленная `Qwen 35B` | текущий индекс | измерить вклад модели |
| C rag-only | локальная `qwen3.5:9b` | новый semantic index | измерить вклад индекса |
| D full hypothesis | удаленная `Qwen 35B` | новый semantic index | проверить основную гипотезу |

Гипотеза считается перспективной, если D заметно лучше A, а прирост не объясняется только
моделью или только индексом.

## 3. Критерии успеха

### Retrieval-level

- `hit@3 >= 0.85` на gold queries.
- `noise@5 = 0` для диагнозных запросов.
- `wrong_population@5 = 0` при фильтре `adults`/`children`.
- В top-3 для D02/D10 есть фрагмент про морфологический диагноз, гистологию, биопсию
  или `H. pylori`.
- В top-3 для D13/D18 есть фрагмент из ГРЛС нужного препарата и нужной секции.

### Product-level

- F1 по train/reference растет относительно baseline.
- Precision по красным дефектам не падает.
- Для `D02` precision важнее recall: спорные случаи подавляются.
- На 9 reference-протоколах нет грубых ложных обвинений.
- У каждого выпущенного RAG/LLM-дефекта есть:
  - цитата из протокола;
  - источник из RAG;
  - короткое объяснение связи между ними.

### Decision gate

По итогам эксперимента должно быть одно из трех решений:

- `GO`: strong model + semantic RAG достаточно хороши, можно двигаться этой веткой.
- `PARTIAL`: semantic RAG нужен, но часть дефектов все равно лучше закрывать правилами.
- `NO-GO`: сильная модель не компенсирует необходимость fact/rule-архитектуры.

## 4. Удаленная Qwen 35B

Ответственный агент: `Remote Model Agent`.

### Что нужно выяснить

- URL удаленного сервера.
- API-совместимость:
  - Ollama-compatible `/api/generate` и `/api/embed`;
  - или OpenAI-compatible `/v1/chat/completions`;
  - или другой формат.
- Точное имя модели, например `qwen3.5:35b`, `qwen3-35b`, `qwen2.5-35b-instruct`.
- Нужна ли авторизация.
- Контекстное окно модели.
- Поддерживает ли structured JSON output.
- Поддерживает ли `temperature = 0`.
- Есть ли отдельная embedding-модель на сервере.

### Текущее состояние кода

В `protocol_quality/heavy/llm_client.py` уже есть env-настройки:

- `OLLAMA_HOST`;
- `BEGOOD_HEAVY_MODEL`;
- `BEGOOD_LIGHT_MODEL`;
- `BEGOOD_EMBED_MODEL`;
- `OLLAMA_MODELS`.

Если удаленный сервер Ollama-compatible и модель видна в `/api/tags`, можно будет
проверять гипотезу почти без архитектурных изменений.

### Потенциальные доработки клиента

Если сервер удаленный, текущий `llm_client.session()` может пытаться делать `ollama pull`
для модели, если не найдет точное имя в `/api/tags`. Для эксперимента нужен безопасный
remote mode:

- `BEGOOD_REMOTE_LLM=1`;
- не запускать локальный `ollama serve`;
- не делать `ollama pull`;
- только проверять доступность `/api/tags` или `/api/generate`;
- поддержать auth header, если нужен:
  - `BEGOOD_LLM_AUTH_HEADER`;
  - или `BEGOOD_LLM_API_KEY`.

Это отдельная небольшая задача, не часть пересборки индекса.

### Smoke tests

Команда для Ollama-compatible сервера:

```bash
OLLAMA_HOST=http://REMOTE:11434 \
BEGOOD_HEAVY_MODEL=MODEL_NAME \
uv run python -m protocol_quality.heavy.llm_client
```

Минимальная проверка:

- модель отвечает на короткий вопрос;
- JSON schema возвращается валидным JSON;
- latency приемлема;
- длинный medical prompt не обрывается;
- повторный запуск с `temperature=0` дает стабильный ответ.

## 5. Новый semantic corpus

Ответственный агент: `Semantic Corpus Agent`.

Цель: перестать индексировать "кусочки PDF" и начать индексировать смысловые единицы.

### Типы чанков

#### 1. Source passage chunks

Очищенный фрагмент исходного документа:

- 400-900 символов;
- не содержит библиографию/оглавление/колонтитулы;
- привязан к `doc_id`, странице, разделу;
- содержит нормальный русский текст без OCR-мусора.

Назначение: цитата и юридически/клинически проверяемый источник.

#### 2. Semantic fact chunks

Короткая карточка факта, созданная из документа:

```text
Факт: хронический гастрит является морфологическим диагнозом.
Источник: КР708_2, раздел 2. Диагностика.
Использовать для: D02, D10.
Ключевые слова: гистология, биопсия, H. pylori, морфологический диагноз.
Популяция: adults.
```

Назначение: хорошо находится поиском и помогает модели быстро понять, зачем фрагмент
нужен.

#### 3. Defect evidence chunks

Карточка "какое доказательство нужно для дефекта":

```text
Дефект D02: основной диагноз не обоснован.
Для гастрита сильное обоснование: гистология биоптата, ЭГДС с биопсией,
подтверждение H. pylori, согласованность с жалобами и анамнезом.
Не выпускать дефект, если данных недостаточно для уверенного обвинения.
```

Назначение: дать 35B-модели инструктивный клинический ориентир прямо из индекса.

#### 4. Standard atomic chunks

Одна строка стандарта = один чанк:

```text
Стандарт K29, взрослые. Инструментальное исследование: A03.16.001 ЭГДС.
Частота применения: 0.76. Использовать при проверке D53/D56/D57.
```

Назначение: точный retrieval по услугам, кодам и обязательности.

#### 5. Drug section chunks

Одна секция инструкции ГРЛС:

- препарат;
- МНН;
- секция;
- возрастные ограничения;
- противопоказания;
- взаимодействия;
- дозировки.

Назначение: D13/D18/D20/D24/D26/D27/D32/D33.

### Новые поля `Chunk`

Нужны или в `Chunk`, или в расширенном metadata JSON:

- `chunk_type`: `source_passage`, `semantic_fact`, `defect_evidence`,
  `standard_atomic`, `drug_section`;
- `doc_type`: `кр`, `стандарт`, `грлс`, `fact`;
- `population`: `adults`, `children`, `any`;
- `section`;
- `section_kind`;
- `page_start`;
- `page_end`;
- `source_path`;
- `fact_key`;
- `defect_codes`;
- `icd_codes`;
- `drug`;
- `mnn`;
- `atc`;
- `keywords`;
- `is_noise`;
- `source_quote`.

## 6. Очистка документов

Ответственный агент: `Cleaning Agent`.

### Клинические рекомендации

Нужно удалить или пометить как `is_noise = true`:

- оглавление;
- список сокращений, если он не нужен для D05/D39/D50/D61;
- библиографию;
- приложения без клинического смысла;
- колонтитулы;
- повторяющиеся шапки;
- номера страниц;
- строки с broken text layer.

Нужно сохранить:

- кодирование МКБ;
- классификацию;
- диагностику;
- жалобы/анамнез/осмотр;
- лабораторные и инструментальные рекомендации;
- лечение;
- дозы и длительность;
- педиатрические симптомы тревоги.

### Стандарт медпомощи

Не индексировать как длинный текст. Извлечь таблицы в атомарные строки:

- тип услуги;
- код услуги;
- наименование;
- частота;
- обязательность;
- связь с дефектами.

### ГРЛС

OCR должен стабильно выделять:

- МНН;
- торговое название, если есть;
- АТХ;
- показания;
- противопоказания;
- с осторожностью;
- взаимодействие;
- способ применения и дозы;
- возрастные ограничения.

Для каждой инструкции сделать OCR quality report:

- сколько страниц;
- сколько символов;
- какие секции найдены;
- какие секции не найдены;
- confidence/proxy quality, если доступно.

## 7. Query planning

Ответственный агент: `Query Planner Agent`.

Цель: для каждого вопроса к RAG создавать не один общий запрос, а пакет семантических
запросов.

### Query bundle

Для одного дефекта строить:

- `clinical_query`: смысловой запрос;
- `keyword_query`: точные якоря;
- `negative_query`: что не должно попасть;
- `source_filter`: тип документа, популяция, секция;
- `expected_chunk_types`: какие типы чанков нужны.

Пример для D02:

```json
{
  "defect_code": "D02",
  "clinical_query": "обоснование диагноза хронический гастрит морфологический диагноз гистология биопсия H. pylori",
  "keyword_query": "гистолог* биопс* морфолог* Helicobacter pylori H. pylori",
  "filters": {
    "doc_type": ["кр", "fact"],
    "population": "from_protocol_age",
    "section_kind": ["diagnosis", "instrumental", "labs"]
  },
  "expected_chunk_types": ["semantic_fact", "source_passage", "defect_evidence"]
}
```

### Query expansion

Добавить словарь расширения:

- `H. pylori`: `Helicobacter pylori`, `НР`, `HP`, `хеликобактер`;
- `ЭГДС`: `ФГДС`, `гастроскопия`, `эзофагогастродуоденоскопия`;
- `биопсия`: `биоптат`, `гистология`, `морфологическое исследование`;
- `13C`: `13С`, `13 C`, `13 С`, `уреазный дыхательный тест`;
- `ИПП`: `омепразол`, `пантопразол`, `эзомепразол`, `рабепразол`;
- `эрозивный`: `эрозии`, `эрозивные изменения`;
- `атрофический`: `атрофия`, `OLGA`, `OLGIM`.

### Population-aware planning

Возраст пациента должен определять retrieval:

- `<18` -> сначала children;
- `>=18` -> adults;
- если возраст неизвестен -> adults + any, но не children-only facts без причины.

Особое правило:

- `K29.2` у детей должен быть flagged как pediatric mismatch или хотя бы попадать в
  evidence для проверки рубрификации.

## 8. Поисковые примочки

Ответственный агент: `Retrieval Agent`.

### 8.1. Hybrid search

Оставить dense + BM25 + RRF, но расширить:

- dense top-20;
- BM25 top-20;
- exact anchors top-20;
- RRF merge;
- затем rerank top-30 -> top-8.

### 8.2. Exact anchor channel

Отдельный канал для точных совпадений:

- `K29.4`;
- `A03.16.001`;
- `A08.16.002`;
- `H. pylori`;
- МНН препаратов;
- АТХ-коды;
- дозы `500 мг`, `1000 мг`, `14 дней`.

Этот канал нужен потому, что dense retrieval часто размывает коды и дозировки.

### 8.3. Metadata boosting

До rerank:

- boost нужного `chunk_type`;
- boost нужного `section_kind`;
- boost exact code match;
- boost matching `defect_codes`;
- penalty long chunks;
- penalty wrong population;
- penalty `is_noise`;
- hard filter wrong `doc_type`.

### 8.4. Reranking

Варианты:

- локальный cross-encoder, если доступен;
- remote 35B reranker на top-20;
- lightweight LLM rerank с JSON:

```json
{
  "relevant": true,
  "reason": "фрагмент говорит о морфологическом подтверждении диагноза",
  "support_level": "strong"
}
```

Правило: reranker не должен видеть весь протокол, только query + chunk. Иначе он начнет
решать задачу детекции вместо оценки релевантности.

### 8.5. Evidence packing

В prompt модели отдавать не top-10 сырых чанков, а пакет:

- 1-2 semantic fact chunks;
- 1-3 source passage chunks;
- 0-2 standard atomic chunks;
- 0-2 drug section chunks;
- explicit source labels.

Пример:

```text
EVIDENCE PACK FOR D02
[fact] Хронический гастрит является морфологическим диагнозом...
[source КР708_2 section 2] ...
[source standard A08.16.002] Гистология биопсийного материала...
```

## 9. Модельный судья на 35B

Ответственный агент: `Judge Agent`.

### Основная идея

Не просить модель "найти все дефекты" из воздуха. Давать ей:

- закрытый список candidate defects;
- поля протокола;
- evidence pack;
- строгую JSON schema;
- политику suppress-on-uncertainty.

### Candidate generation

Перед вызовом 35B собрать кандидатов:

- по пустым разделам и простым правилам;
- по признакам текста;
- по routes;
- по retrieval evidence.

35B получает не 64 дефекта сразу, а 3-10 релевантных кандидатов.

### JSON schema

Ответ модели по каждому кандидату:

```json
{
  "code": "D02",
  "decision": "emit|suppress",
  "confidence": "low|medium|high",
  "protocol_quote": "...",
  "evidence_ids": ["chunk-123", "fact-diagnosis-morphology-adult"],
  "reason": "короткое объяснение",
  "needs_human_review": true
}
```

### Suppression policy

- `confidence = low` -> suppress.
- Нет `protocol_quote` -> suppress.
- Нет `evidence_ids` для RAG-дефекта -> suppress.
- D02 emit только при `confidence = high`.
- Если модель говорит "возможно", "может быть", "не хватает данных" -> suppress или
  `needs_human_review` без дефекта.

### Prompt rules

В system prompt:

- "ложное обвинение дороже пропуска";
- "не используй знания вне evidence pack для обвинения";
- "если источник не подтверждает дефект, suppress";
- "выбирай только коды из закрытого списка";
- "не дублируй дефекты".

## 10. Экспериментальные артефакты

Ответственный агент: `Experiment Agent`.

### Новые файлы

Рекомендуемые:

- `docs/rag_strong_model_experiment.md` - результаты эксперимента;
- `docs/rag_semantic_corpus_inventory.md` - отчет по корпусу;
- `docs/rag_semantic_retrieval_benchmark.md` - retrieval-метрики;
- `data/knowledge/rag_eval/gold_queries.jsonl` - gold queries;
- `data/knowledge/query_expansions.json` - расширения запросов;
- `data/knowledge/semantic_chunks.jsonl` - опциональный промежуточный слой;
- `data/knowledge/index_semantic/` - экспериментальный индекс, не заменять текущий.

### Почему отдельный `index_semantic`

Чтобы не ломать текущий рабочий индекс и можно было сравнить:

- current index;
- semantic index;
- semantic index with fact chunks;
- semantic index with rerank.

Если эксперимент удастся, потом можно будет заменить дефолтный `data/knowledge/index/`.

## 11. Порядок работ

### Спринт 1. Remote 35B smoke

1. Получить URL, имя модели и способ авторизации.
2. Проверить `/api/tags` или аналог.
3. Проверить generate.
4. Проверить JSON schema.
5. Проверить длинный medical prompt.
6. Зафиксировать latency и стабильность.

Гейт: модель стабильно отвечает JSON-ом и не требует ручных правок ответов.

### Спринт 2. Semantic chunking MVP

1. Очистить КР от библиографии/оглавления.
2. Добавить `section_kind`.
3. Создать первые semantic fact chunks:
   - диагноз морфологический;
   - гистология/биопсия;
   - H. pylori;
   - adult/children ICD;
   - тревожные симптомы детей;
   - стандартные исследования;
   - базовые схемы терапии.
4. Собрать `index_semantic`.
5. Прогнать 20 smoke queries.

Гейт: diagnosis queries достают правильные клинические фрагменты в top-3.

### Спринт 3. Retrieval benchmark

1. Создать `gold_queries.jsonl`.
2. Реализовать или временно собрать evaluation script.
3. Сравнить:
   - current index;
   - semantic source-only;
   - semantic + fact chunks;
   - semantic + fact chunks + rerank.
4. Выбрать лучшую конфигурацию.

Гейт: semantic retrieval явно лучше current retrieval по hit@3/noise/wrong_population.

### Спринт 4. 35B judge over evidence packs

1. Сделать prompt для candidate defects.
2. Сделать evidence pack.
3. Прогнать 40 train-протоколов:
   - current index + 9B;
   - current index + 35B;
   - semantic index + 9B;
   - semantic index + 35B.
4. Разобрать FP по красным дефектам.

Гейт: full hypothesis дает прирост без шквала ложных D02/D13/D18.

### Спринт 5. Reference review

1. Прогнать 9 reference-протоколов.
2. Сохранить trace по каждому.
3. Вручную оценить спорные дефекты.
4. Зафиксировать решение GO/PARTIAL/NO-GO.

Гейт: на реальных протоколах модель не выглядит опасно самоуверенной.

## 12. A/B-команды

Текущий baseline:

```bash
uv run python scripts/eval_compare.py --file data/dataset/dataset.xlsx --split train --limit 40 --light light-core --heavy rag-heavy
```

Remote 35B на текущем индексе:

```bash
OLLAMA_HOST=http://REMOTE:11434 \
BEGOOD_HEAVY_MODEL=MODEL_NAME \
uv run python scripts/eval_compare.py --file data/dataset/dataset.xlsx --split train --limit 40 --light light-core --heavy rag-heavy
```

Пересборка экспериментального индекса должна быть отдельной командой, например:

```bash
uv run python scripts/build_semantic_rag_index.py --out data/knowledge/index_semantic
```

Запуск с semantic index лучше сделать через env:

```bash
BEGOOD_RAG_INDEX_DIR=data/knowledge/index_semantic \
OLLAMA_HOST=http://REMOTE:11434 \
BEGOOD_HEAVY_MODEL=MODEL_NAME \
uv run python scripts/eval_compare.py --file data/dataset/dataset.xlsx --split train --limit 40 --light light-core --heavy rag-heavy
```

Если `BEGOOD_RAG_INDEX_DIR` еще не поддержан кодом, это маленькая инфраструктурная
доработка для эксперимента.

## 13. Что считать хорошим результатом

### Сильный положительный сигнал

- 35B + semantic RAG уменьшает FP по клиническим суждениям.
- D02/D10 становятся аккуратнее, а не агрессивнее.
- Модель лучше отличает:
  - отсутствие данных;
  - частичное обоснование;
  - явное отсутствие обоснования.
- На reference-протоколах врачебно спорные случаи помечаются как `needs_human_review`,
  а не как уверенный дефект.

### Слабый положительный сигнал

- Retrieval стал сильно лучше, но модель все равно ошибается.
- Тогда semantic RAG стоит сохранить, а judge/rulebook дорабатывать по первому плану.

### Отрицательный сигнал

- 35B стала увереннее, но не точнее.
- Растут ложные красные дефекты.
- Модель игнорирует evidence pack и рассуждает "из головы".
- Rerank красивый, но product metrics не растут.

## 14. Риски

### Remote latency

35B может быть медленной. Нужно мерить:

- средний latency на один candidate pack;
- p95;
- полный протокол;
- стоимость повторных rerank-вызовов.

Митигация:

- candidate generation;
- batch prompts;
- кеширование retrieval;
- rerank только при спорных top-k.

### Overconfidence

Большая модель может звучать убедительно даже при слабых evidence.

Митигация:

- strict JSON;
- suppress-on-uncertainty;
- evidence ids required;
- D02 high-only;
- manual reference review.

### Index contamination

Semantic fact chunks могут начать подменять источник и усиливать ошибочную
интерпретацию.

Митигация:

- каждый fact chunk должен ссылаться на source passage;
- в evidence pack всегда давать source passage рядом с semantic fact;
- запрещать emit, если есть только synthetic fact без source.

### API incompatibility

Удаленный сервер может быть не Ollama-compatible.

Митигация:

- сделать thin provider interface;
- `OllamaProvider`;
- `OpenAICompatibleProvider`;
- общий метод `generate_json`.

## 15. Definition of Done

Эксперимент завершен, когда есть:

- smoke report по remote 35B;
- semantic corpus inventory;
- experimental `index_semantic`;
- retrieval benchmark до/после;
- product benchmark по четырем конфигурациям A/B/C/D;
- traces для спорных случаев;
- финальное решение `GO`, `PARTIAL` или `NO-GO`;
- список, какие идеи переносим в основной план.

## 16. Что пока не делаем

- Не удаляем и не переписываем `rag_improvement_agent_plan.md`.
- Не заменяем дефолтный `data/knowledge/index/` до завершения эксперимента.
- Не вкладываемся сразу в полный rulebook.
- Не делаем fine-tuning.
- Не доверяем 35B без evidence pack.
- Не оцениваем успех только по красивым ответам модели.
- Не смешиваем этот эксперимент с продуктовым включением `rag-heavy` без gate.

