# Запуск semantic RAG

Этот документ описывает запуск текущей реализации из ветки
`codex/semantic-rag-strong-model`: один размеченный пример, равномерный batch,
выбор defect scope и модели, работа через Ollama или OpenAI-compatible vLLM,
пересборка индекса и проверка retrieval.

Основные экспериментальные CLI:

- `scripts/run_traced_rag_example.py` — одна строка датасета и один полный JSON trace;
- `scripts/run_traced_rag_batch.py` — равномерная выборка строк и сводка метрик;
- `scripts/build_semantic_rag_index.py` — пересборка sparse или dense индекса;
- `scripts/evaluate_semantic_retrieval.py` — retrieval benchmark без запуска judge.

Trace-скрипты работают с размеченными `.xlsx`: они не только находят дефекты, но и
сравнивают результат с эталоном, считают TP/FP/FN, балл и уровень качества.

## 1. Требования

- Git;
- Python 3.11 или новее;
- `uv`;
- Ollama для локального режима либо доступный OpenAI-compatible vLLM endpoint;
- достаточно свободного места для Python-окружения и моделей;
- права на запись в каталог с моделями и каталог результатов.

Для `qwen3.5:9b` практический ориентир — 16–32 ГБ RAM; GPU с 12–16 ГБ VRAM заметно
ускоряет запуск. CPU-only режим возможен, но batch будет выполняться существенно
дольше.

## 2. Получение кода и установка зависимостей

```bash
git clone \
  --branch codex/semantic-rag-strong-model \
  https://github.com/Dont4rootMe/begood-institute-documentation.git

cd begood-institute-documentation
uv sync
```

Если репозиторий уже клонирован:

```bash
git fetch origin
git switch codex/semantic-rag-strong-model
git pull --ff-only
uv sync
```

Быстрая проверка окружения:

```bash
uv run pytest -q
```

Все команды ниже следует выполнять из корня репозитория.

## 3. Готовые датасеты, scope и индексы

В ветке уже сохранены оба sparse-индекса, поэтому для обычного запуска пересобирать
их не нужно.

| Режим | Датасет | Scope | Индекс |
| --- | --- | --- | --- |
| Базовый эксперимент | `data/dataset/dataset.xlsx` | `train_defects` | `data/knowledge/index_semantic_train` |
| Полный набор кодов | `data/dataset/dataset_augmented_v2.xlsx` | `full_defects` | `data/knowledge/index_semantic_full` |

Состав датасетов:

- `dataset.xlsx`: 609 строк — 9 `reference`, 420 `train`, 180 `test`;
- `dataset_augmented_v2.xlsx`: те же 609 строк плюс 365 строк
  `Источник=synthetic_aug_v2`, все новые строки относятся к `split=train`;
- чтобы выбрать только новые augmented-строки, передавайте
  `--source synthetic_aug_v2`.

Scope:

- `train_defects` — только коды из версионируемого train scope;
- `full_defects` — весь актуальный `data/dictionary.json`.

Scope и индекс должны совпадать. Не следует запускать `full_defects` на
`index_semantic_train` или `train_defects` на `index_semantic_full`: это делает
эксперимент логически несогласованным.

Текущие индексы:

| Индекс | Чанков | КР | ГРЛС | Стандарты | Fact/evidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| `index_semantic_train` | 930 | 850 | 37 | 40 | 3 |
| `index_semantic_full` | 1351 | 850 | 456 | 40 | 5 |

Оба индекса сейчас sparse: BM25 + exact anchors, без dense-векторов.

## 4. Локальная модель через Ollama

Значения по умолчанию:

| Настройка | Значение |
| --- | --- |
| LLM provider | `ollama` |
| Embedding provider | `ollama` |
| Ollama URL | `http://127.0.0.1:11434` |
| Heavy model | `qwen3.5:9b` |
| Embedding model | `bge-m3` |
| Каталог моделей | `.ollama.nosync` внутри репозитория |

Переменные окружения:

```bash
export BEGOOD_LLM_PROVIDER=ollama
export BEGOOD_EMBED_PROVIDER=ollama
export OLLAMA_HOST=http://127.0.0.1:11434
export OLLAMA_MODELS="$PWD/.ollama.nosync"
export BEGOOD_EMBED_MODEL=bge-m3
```

`--model` у trace-скриптов выбирает генеративную модель и имеет приоритет для
конкретного запуска. Проверенный вариант:

```bash
export BEGOOD_RUN_MODEL=qwen3.5:9b
```

Можно указать любой доступный Ollama tag, который умеет достаточно надёжно возвращать
structured JSON. Сначала проверьте точное имя:

```bash
ollama list
```

Если Ollama уже запущена, код переиспользует её и не останавливает после анализа. Если
на `OLLAMA_HOST` никто не отвечает, код запускает `ollama serve`, ждёт готовности,
докачивает отсутствующие модели и останавливает только созданный им процесс.

Модели можно скачать заранее:

```bash
ollama pull qwen3.5:9b
ollama pull bge-m3
```

## 5. Удалённая модель через vLLM

Поддерживается OpenAI-compatible сервер с endpoint:

- `GET /models`;
- `POST /chat/completions`;
- `POST /embeddings` — нужен для построения dense-индекса.

Пример окружения:

```bash
export BEGOOD_LLM_PROVIDER=vllm
export BEGOOD_EMBED_PROVIDER=vllm
export LLM_BASE_URL=https://llm.example.internal/v1
export LLM_API_KEY='replace-with-secret'
export BEGOOD_HEAVY_MODEL='exact-model-id-from-vllm'
export BEGOOD_EMBED_MODEL='exact-embedding-model-id'
```

Для trace обязательно передавайте тот же model id:

```bash
--model "$BEGOOD_HEAVY_MODEL"
```

`LLM_API_KEY` нельзя коммитить в репозиторий или сохранять в trace-каталог. На сервере
его следует передавать через secret manager, защищённый environment file или настройки
оркестратора.

## 6. Два полных сценария запуска

### Сценарий A: одна запись из дефолтного датасета, базовые дефекты, Ollama

Сценарий берёт строку `№182` из `split=train`, использует `train_defects` и
соответствующий train-индекс. Модель выбирается переменной `BEGOOD_RUN_MODEL`.

```bash
git switch codex/semantic-rag-strong-model
uv sync

export BEGOOD_LLM_PROVIDER=ollama
export BEGOOD_EMBED_PROVIDER=ollama
export OLLAMA_HOST=http://127.0.0.1:11434
export OLLAMA_MODELS="$PWD/.ollama.nosync"
export BEGOOD_EMBED_MODEL=bge-m3
export BEGOOD_RUN_MODEL=qwen3.5:9b

mkdir -p docs/rag_traces/manual

uv run python scripts/run_traced_rag_example.py \
  --dataset data/dataset/dataset.xlsx \
  --split train \
  --row-id 182 \
  --scope train_defects \
  --index data/knowledge/index_semantic_train \
  --model "$BEGOOD_RUN_MODEL" \
  --out docs/rag_traces/manual/default_train_182.json
```

Результат — один JSON с исходной строкой, нормализованным протоколом, query bundle,
retrieval hits, evidence pack, всеми prompts, сырыми ответами модели, findings и
истинными метриками.

### Сценарий B: все новые augmented-записи, полный набор дефектов, Ollama

В `dataset_augmented_v2.xlsx` находятся 365 новых строк
`Источник=synthetic_aug_v2`. У всех семь клинических полей заполнены, поэтому
`--count 365 --max-empty 0` обрабатывает весь augmented-набор ровно по одному разу.

Это большой и дорогой запуск: он делает несколько LLM-вызовов на каждую строку. Для
smoke-проверки сначала замените `--count 365` на `--count 2` или `--count 10`.

```bash
git switch codex/semantic-rag-strong-model
uv sync

export BEGOOD_LLM_PROVIDER=ollama
export BEGOOD_EMBED_PROVIDER=ollama
export OLLAMA_HOST=http://127.0.0.1:11434
export OLLAMA_MODELS="$PWD/.ollama.nosync"
export BEGOOD_EMBED_MODEL=bge-m3
export BEGOOD_RUN_MODEL=qwen3.5:9b

mkdir -p docs/rag_traces/manual

uv run python scripts/run_traced_rag_batch.py \
  --dataset data/dataset/dataset_augmented_v2.xlsx \
  --split train \
  --source synthetic_aug_v2 \
  --count 365 \
  --max-empty 0 \
  --scope full_defects \
  --index data/knowledge/index_semantic_full \
  --model "$BEGOOD_RUN_MODEL" \
  --out-dir docs/rag_traces/manual/augmented_full_all
```

Результат:

- `selection.json` — выбранные строки, истинные баллы, уровни и target scores;
- `train_<id>.json` — полный trace каждой строки;
- `summary.json` — micro/macro metrics, MAE балла, band accuracy, метрики по уровням и
  кодам, статистика retrieval, D02 confusion и использованные grounding blocks.

## 7. Запуск одной строки: все опции

Справка:

```bash
uv run python scripts/run_traced_rag_example.py --help
```

| Опция | Обязательность и default | Назначение |
| --- | --- | --- |
| `--row-id` | default `182` | Значение колонки `№`; передаётся строкой |
| `--split` | default `train` | Дополнительный ключ поиска строки: `reference`, `train` или `test` |
| `--dataset` | default `data/dataset/dataset.xlsx` | `.xlsx` с листом `Датасет` и ожидаемой схемой колонок |
| `--index` | default `data/knowledge/index_semantic_train` | Каталог semantic index |
| `--scope` | default `train_defects` | `train_defects` или `full_defects` |
| `--model` | default `qwen3.5:9b` | Ollama tag или точный vLLM model id |
| `--out` | обязательно | Путь итогового JSON trace |

Строка ищется по паре `split + №`. Если пара отсутствует, скрипт завершится с
`LookupError`.

`--out` — файл, а не каталог. Скрипт автоматически создаёт отсутствующие родительские
каталоги.

## 8. Batch: все опции

Справка:

```bash
uv run python scripts/run_traced_rag_batch.py --help
```

| Опция | Default | Назначение |
| --- | --- | --- |
| `--dataset` | `data/dataset/dataset.xlsx` | Входной размеченный `.xlsx` |
| `--split` | `train` | Допускаются только строки указанного split |
| `--source` | не задан | Точное значение колонки `Источник`; например, `synthetic_aug_v2` |
| `--count` | `10` | Число уникальных строк для запуска |
| `--max-empty` | `1` | Максимум пустых полей среди семи клинических разделов |
| `--scope` | `train_defects` | `train_defects` или `full_defects` |
| `--index` | `data/knowledge/index_semantic_train` | Каталог semantic index |
| `--model` | `qwen3.5:9b` | Ollama tag или vLLM model id |
| `--out-dir` | `docs/rag_traces/batch_10_uniform_<date>` | Каталог batch traces и сводки |

Семь полей, учитываемых в `--max-empty`:

1. `Жалобы`;
2. `Анамнез текущего заболевания`;
3. `Осмотр`;
4. `Основной диагноз`;
5. `Лабораторные исследования`;
6. `Инструментальные исследования`;
7. `Лекарственные средства`.

Практические значения:

- `--max-empty 0` — только полностью заполненные протоколы;
- `--max-empty 1` — текущий default для равномерной экспериментальной выборки;
- `--max-empty 7` — не фильтровать по заполненности.

Batch не берёт первые `N` строк. Он строит равномерную сетку между минимальным и
максимальным истинным баллом среди строк после фильтров `split/source`, затем для каждой
точки выбирает ближайшую ещё не использованную строку. При равенстве предпочитается
меньше пустых полей, затем меньший числовой `№`.

Если после фильтра `max-empty` осталось меньше строк, чем указано в `--count`, запуск
останавливается до обращения к модели.

## 9. Переменные окружения

| Переменная | Варианты / default | Где используется |
| --- | --- | --- |
| `BEGOOD_LLM_PROVIDER` | `ollama` / `vllm`, default `ollama` | Генерация LLM |
| `BEGOOD_EMBED_PROVIDER` | `ollama` / `vllm`, default `ollama` | Dense embeddings |
| `BEGOOD_HEAVY_MODEL` | default `qwen3.5:9b` | Модель по умолчанию вне явного `--model` |
| `BEGOOD_EMBED_MODEL` | default `bge-m3` | Построение/использование dense-векторов |
| `OLLAMA_HOST` | default `http://127.0.0.1:11434` | Ollama API |
| `OLLAMA_MODELS` | default `.ollama.nosync` | Локальный каталог моделей |
| `LLM_BASE_URL` | обязательно для vLLM | OpenAI-compatible base URL, обычно с `/v1` |
| `LLM_API_KEY` | обязательно для vLLM | Bearer token |
| `BEGOOD_DEFECT_SCOPE` | `train_defects` / `full_defects` | Trace-скрипты выставляют автоматически из `--scope` |
| `BEGOOD_RAG_INDEX_DIR` | путь | Trace-скрипты выставляют автоматически из `--index` |

## 10. Пересборка semantic index

Готовые индексы уже лежат в Git. Пересборка нужна после изменения корпуса, semantic
chunks, scope metadata или embedding model.

Справка:

```bash
uv run python scripts/build_semantic_rag_index.py --help
```

Опции:

| Опция | Назначение |
| --- | --- |
| `--scope` | Обязательно: `train_defects` или `full_defects` |
| `--out` | Обязательно: каталог нового индекса |
| `--sparse-only` | BM25 + exact anchors без dense embeddings |
| `--facts-only` | CI/smoke: не извлекать PDF, взять только `semantic_chunks.jsonl` |

Sparse train:

```bash
uv run python scripts/build_semantic_rag_index.py \
  --scope train_defects \
  --out data/knowledge/index_semantic_train \
  --sparse-only
```

Sparse full:

```bash
uv run python scripts/build_semantic_rag_index.py \
  --scope full_defects \
  --out data/knowledge/index_semantic_full \
  --sparse-only
```

Для dense-индекса уберите `--sparse-only`. Тогда должен быть доступен
`BEGOOD_EMBED_PROVIDER`, а `BEGOOD_EMBED_MODEL` должен указывать на embedding model.

Не пересобирайте версионируемый индекс параллельно с запущенным анализом: сборщик
перезаписывает его файлы.

## 11. Retrieval benchmark

Benchmark не вызывает генеративную модель и проверяет retrieval по gold queries:
hit@3, noise@5, wrong population и out-of-scope.

```bash
uv run python scripts/evaluate_semantic_retrieval.py \
  --index data/knowledge/index_semantic_train \
  --scope train_defects

uv run python scripts/evaluate_semantic_retrieval.py \
  --index data/knowledge/index_semantic_full \
  --scope full_defects \
  --out docs/rag_retrieval_full_result.json
```

Опции:

| Опция | Обязательность и default | Назначение |
| --- | --- | --- |
| `--index` | обязательно | Проверяемый индекс |
| `--scope` | обязательно | `train_defects` или `full_defects` |
| `--gold` | `data/knowledge/rag_eval/gold_queries.jsonl` | Свой набор gold queries |
| `--out` | не задан | Дополнительно сохранить JSON; результат всегда печатается в stdout |

## 12. Содержимое trace

Одиночный `train_<id>.json` содержит:

- `configuration` — dataset, scope, index, provider, модель и runtime;
- `dataset_record` — исходная размеченная строка;
- `protocol` — нормализованный документ;
- `query_bundle` — route, clinical/keyword query и hard filters;
- `retrieval` — найденные чанки, RRF score и ранги каналов;
- `evidence_pack` — контекст, переданный D02 judge;
- `model_calls` — JSON Schema, kwargs, полный prompt, raw и parsed response;
- `findings` — light/heavy дефекты;
- `metrics` — TP/FP/FN, P/R/F1, истинный и предсказанный балл и уровень;
- `criteria` — результат по всем семи критериям.

Trace содержит полный текст медицинской записи и ответы модели. На реальных данных его
следует считать чувствительным медицинским артефактом: хранить в закрытом каталоге,
ограничивать права, не коммитить без обезличивания и задавать срок удаления.

## 13. Типичные ошибки

### `ollama не установлена`

Установите Ollama на хосте либо переключитесь на `BEGOOD_LLM_PROVIDER=vllm`.

### Ollama не отвечает

Проверьте:

```bash
curl "$OLLAMA_HOST/api/tags"
```

Если сервер удалённый, убедитесь, что адрес доступен с машины запуска. Не публикуйте
Ollama `11434` напрямую в интернет.

### Модель не найдена или долго скачивается

```bash
ollama list
ollama pull qwen3.5:9b
ollama pull bge-m3
```

Имя в `--model` должно в точности совпадать с tag в `ollama list` или model id vLLM.

### `Строка №... split=... не найдена`

Проверьте одновременно `--row-id`, `--split` и `--dataset`. Один и тот же номер нельзя
искать в произвольном split.

### Недостаточно строк для batch

Уменьшите `--count`, увеличьте `--max-empty` или проверьте точное значение `--source`.

### Scope и индекс не совпадают

Используйте пары из раздела 3. При кастомном индексе проверьте `inventory.json` и
`manifest.json` внутри его каталога.

### Плохой или оборванный JSON модели

Попробуйте более сильную instruction-following модель. Raw response и ошибка parsing
сохраняются в `model_calls`, поэтому причину можно проверить в trace.

### Запуск завершился, но dense retrieval отсутствует

Текущие версионируемые индексы sparse-only. Для dense retrieval пересоберите нужный
индекс без `--sparse-only` и используйте тот же embedding model при построении и
эксплуатации.

## 14. Ограничения текущей версии

- Это экспериментальный pipeline, а не подтверждённое медицинское решение.
- Текущая конфигурация `qwen3.5:9b + sparse semantic RAG` получила verdict `NO-GO` по
  качеству; результаты требуют экспертной проверки.
- Batch выполняется синхронно и последовательно.
- Повторный запуск в тот же `--out-dir` может перезаписать trace с тем же row id.
- Изменение модели, scope, индекса или выборки меняет эксперимент; для честного A/B
  фиксируйте `selection.json` и сравнивайте одинаковые строки.
