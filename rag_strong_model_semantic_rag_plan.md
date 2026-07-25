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

## 0. Два режима покрытия дефектов

Система должна поддерживать два явных режима:

- `train_defects` - анализировать только дефекты, реально встречавшиеся в train-части
  исходного датасета;
- `full_defects` - анализировать все дефекты из актуального `data/dictionary.json`.

Режим - это не финальный фильтр после ответа модели. Он должен до начала анализа
определять:

- допустимый набор candidate defects;
- доступные маршруты поиска;
- типы и секции источников;
- query bundles;
- состав evidence pack;
- JSON schema для модельного судьи;
- набор retrieval- и product-метрик.

Предлагаемый runtime-флаг:

```bash
BEGOOD_DEFECT_SCOPE=train_defects
BEGOOD_DEFECT_SCOPE=full_defects
```

Значение по умолчанию на этапе воспроизведения train-метрик:
`BEGOOD_DEFECT_SCOPE=train_defects`. Для продуктовой полной проверки режим должен
передаваться явно; не следует незаметно переключать его на `full_defects`.

### `train_defects`

На текущем аудите исходного train найдено 28 кодов:

```text
D02 D03 D04 D06 D09 D11 D14 D15 D24 D29 D31
D34 D36 D38 D39 D41 D42 D46 D48 D52 D53 D54
D57 D58 D60 D61 DS01 DS02
```

Список нельзя дублировать вручную в нескольких модулях. Нужен один версионируемый
артефакт, например:

```text
data/knowledge/defect_scopes/train_defects.json
```

Он должен генерироваться из зафиксированной train-выборки и содержать:

- fingerprint исходного файла и split;
- дату построения;
- количество строк;
- список кодов;
- частоты кодов;
- ссылку на версию `data/dictionary.json`;
- ошибку сборки, если в датасете встретился код, отсутствующий в словаре.

В этом режиме нельзя:

- генерировать кандидатов для кодов вне списка;
- делать RAG-запросы для кодов вне списка;
- передавать такие коды в enum JSON schema модельного судьи;
- принимать от модели код вне scope, даже если модель уверена;
- загружать evidence "на всякий случай" для неактивных классов дефектов.

Практическое следствие: в исходном train нет `D13` и `D18`, поэтому не нужны запросы
к секциям ГРЛС "взаимодействия", "противопоказания" и "с осторожностью". Это уменьшит
число нерелевантных drug chunks и вероятность того, что модель начнет находить опасные,
но не размеченные в train свойства терапии.

При этом нельзя автоматически исключать из `train_defects` все сведения о лекарствах.
Например, `D24` проверяет дозу части препаратов, `D29` - указание МНН, `D31` -
продолжительность терапии. Для них нужны отдельные маршруты:

- структурная проверка наличия дозы/МНН/длительности - обычно без RAG;
- проверка корректности дозы, если она входит в эксперимент, - КР и только нужные
  секции "способ применения и дозы" ГРЛС;
- противопоказания и взаимодействия - отключены.

Начальная маршрутизация 28 train-кодов для последующей проверки на gold-наборе:

| Маршрут | Коды | Что передавать |
| --- | --- | --- |
| `structural_only` | D03, D06, D09, D29, D31, D34, D39, D41, D58, D61, DS01, DS02 | Поля протокола, regex/parser, словарь МКБ или лекарств; клинический RAG не вызывать |
| `protocol_semantic` | D36, D38, D42, D46, D60 | Только релевантные поля самого протокола и критерий качества; внешние КР обычно не нужны |
| `clinical_rag` | D02, D04, D11, D14, D15, D24 | КР/классификация/терапия; для D24 drug dosage только при проверке корректности, а не простого отсутствия |
| `standard_rag` | D48, D52, D53, D54, D57 | КР + атомарные строки стандарта с разделением лабораторных и инструментальных исследований |

Это стартовая гипотеза маршрутизации, а не вечная ручная таблица. Для каждого кода нужно
проверить по размеченным train-примерам, действительно ли внешний источник меняет
решение. Если не меняет, маршрут следует упростить до `structural_only` или
`protocol_semantic`.

Даже внутри одного кода query зависит от подзадачи. Для D24 сначала проверяется
наличие дозы. Если дозы нет, дефект решается структурно и RAG не вызывается. Только
если доза указана и требуется проверить ее корректность, создается запрос к дозировке
конкретного препарата с учетом возраста и схемы терапии.

### `full_defects`

Допустимые коды загружаются из актуального `data/dictionary.json`. Для каждого кода
должен существовать route profile с одним из статусов:

- `structural_only` - внешний источник не нужен;
- `rag_required` - дефект нельзя уверенно проверить без источника;
- `rag_optional` - источник помогает, но не обязателен;
- `unsupported` - пока не реализован, модель не должна импровизировать.

В этом режиме включаются полные маршруты ГРЛС:

- взаимодействия для `D13`;
- противопоказания и возрастные ограничения для `D18`;
- дозировки, кратность и длительность для соответствующих лекарственных дефектов;
- показания и место препарата в терапии для проверки обоснованности назначения.

### Как хранить индексы

Рекомендуемая схема - один канонический очищенный semantic corpus и два
воспроизводимых индексных manifest:

```text
data/knowledge/semantic_corpus/
data/knowledge/index_semantic_train/
data/knowledge/index_semantic_full/
```

`index_semantic_train` включает только chunk types и секции, достижимые из маршрутов
28 train-кодов. `index_semantic_full` включает весь клинически значимый корпус.
Исходные нормализованные chunks общие, поэтому OCR, очистка и разметка не дублируются.

Для локальной отладки допустим один физический vector store с обязательным фильтром
`defect_scopes`, но benchmark должен отдельно проверить, что ANN-фильтрация не
пропускает full-only chunks в `train_defects`.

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
- `out_of_scope@k = 0`: retrieval не возвращает chunks, предназначенные только для
  дефектов вне активного scope.
- В top-3 для D02/D10 есть фрагмент про морфологический диагноз, гистологию, биопсию
  или `H. pylori`.
- В `full_defects` в top-3 для D13/D18 есть фрагмент из ГРЛС нужного препарата и
  нужной секции.
- В `train_defects` запросы D13/D18 вообще не создаются, а секции противопоказаний и
  взаимодействий не попадают в retrieval.

### Product-level

- F1 по train/reference растет относительно baseline.
- Train-метрики считаются в `train_defects`; отдельно нужен full-scope regression,
  чтобы оптимизация под train не маскировала поломку полного словаря.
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

## 4. Переключаемый inference provider: Ollama или удаленная Qwen 35B

Ответственный агент: `Remote Model Agent`.

### Что нужно выяснить

- `LLM_BASE_URL` удаленного сервера.
- `LLM_API_KEY` для bearer-авторизации.
- Точное имя модели из `GET {LLM_BASE_URL}/models`.
- Контекстное окно модели.
- Поддерживает ли сервер OpenAI/vLLM-compatible endpoint:
  - `GET /models`;
  - `POST /chat/completions`.
- Поддерживает ли structured JSON output нативно или JSON придется требовать промптом.
- Поддерживает ли `temperature = 0`.
- Есть ли отдельный `/embeddings`. Если нет, dense embeddings для RAG оставляем локально
  через Ollama `bge-m3`.

### Текущее состояние кода

Сейчас `protocol_quality/heavy/llm_client.py` завязан на локальный Ollama lifecycle:

- `OLLAMA_HOST`;
- `BEGOOD_HEAVY_MODEL`;
- `BEGOOD_LIGHT_MODEL`;
- `BEGOOD_EMBED_MODEL`;
- `OLLAMA_MODELS`.

Для эксперимента нужен условный переключатель provider-а:

- `BEGOOD_LLM_PROVIDER=ollama` - текущий локальный режим;
- `BEGOOD_LLM_PROVIDER=vllm` - удаленная модель через интерфейс:
  - `LLM_BASE_URL`;
  - `LLM_API_KEY`;
  - `GET /models`;
  - `POST /chat/completions`.

Отдельно нужен provider для embeddings:

- `BEGOOD_EMBED_PROVIDER=ollama` - локальный `bge-m3`, дефолт для эксперимента;
- `BEGOOD_EMBED_PROVIDER=vllm` - только если удаленный сервер дает совместимый
  `/embeddings`.

Это важно: удаленная 35B нужна как генеративный судья, но текущий dense retrieval вызывает
`client.embed()`. Если vLLM-клиент будет chat-only, embeddings надо явно делегировать
локальному Ollama-клиенту или отдельному embedding provider-у.

### Потенциальные доработки клиента

В `llm_client.py` лучше сохранить публичный контракт, которым уже пользуется код:

- `session(...)`;
- `Client.generate(...) -> tuple[str, float]`;
- `Client.json(...) -> tuple[Any, float]`;
- `Client.embed(...) -> list[list[float]]`.

А внутри сделать provider-ветвление.

#### OllamaProvider

Текущий режим:

- запускает `ollama serve`, если нужно;
- проверяет `/api/tags`;
- делает `ollama pull`;
- вызывает `/api/generate`;
- вызывает `/api/embed`.

#### VllmProvider

Новый режим по интерфейсу, который уже есть на сервере:

- читает `LLM_BASE_URL = os.environ["LLM_BASE_URL"].rstrip("/")`;
- читает `LLM_API_KEY = os.environ["LLM_API_KEY"]`;
- создает `requests.Session()`;
- ставит `session.trust_env = False`;
- добавляет headers:
  - `Authorization: Bearer {LLM_API_KEY}`;
  - `Content-Type: application/json`;
- `list_models()` делает `GET {BASE_URL}/models`;
- `chat()` делает `POST {BASE_URL}/chat/completions`;
- payload:
  - `model`;
  - `messages`;
  - `temperature`;
  - `max_tokens`, дефолт `16384`;
- ответ берет из `data["choices"][0]["message"]["content"]`.

#### Известный контракт удаленного интерфейса

API сейчас считаем не гипотетическим, а заданным предоставленным примером. Проверять
подключение в этой итерации не нужно; планируем реализацию по форме этого клиента.

Минимальные зависимости:

- стандартная библиотека: `os`, `time`, `typing.Any`;
- HTTP-клиент: `requests`;
- `from __future__ import annotations` в реальном файле, если нужен postponed evaluation
  аннотаций.

Ожидаемые переменные окружения:

- `LLM_BASE_URL` - базовый URL API, нормализуется через `.rstrip("/")`;
- `LLM_API_KEY` - bearer token;
- `BEGOOD_LLM_PROVIDER=vllm` - наш флаг выбора удаленного provider-а;
- `BEGOOD_HEAVY_MODEL` - опционально, конкретная модель; если не задана, берется первая
  модель из `list_models()`;
- `BEGOOD_EMBED_PROVIDER=ollama` - рекомендуемый дефолт, потому что предоставленный
  интерфейс описывает chat-completions, а не embeddings.

Поведение при отсутствии env:

- в notebook/example-клиенте `os.environ["LLM_BASE_URL"]` и `os.environ["LLM_API_KEY"]`
  падают сразу при импорте;
- в продуктовом `protocol_quality/heavy/llm_client.py` лучше падать только если выбран
  `BEGOOD_LLM_PROVIDER=vllm`, чтобы локальный Ollama-режим не требовал удаленные env;
- ошибка должна быть явной: какой env отсутствует и какой provider выбран.

Константы удаленного клиента:

```python
BASE_URL = os.environ["LLM_BASE_URL"].rstrip("/")
API_KEY = os.environ["LLM_API_KEY"]
DEFAULT_MAX_TOKENS = 16384
```

`DEFAULT_MAX_TOKENS = 16384` важно сохранить для 35B-судьи: медицинский evidence pack,
JSON-ответы и несколько кандидатов могут быть длиннее текущих коротких локальных запросов.
При этом в местах, где нужен короткий ответ, `max_tokens` передается явно меньше.

Базовый system prompt из предоставленного интерфейса:

```text
Отвечай на русском языке.

Если запрос требует написать код, скрипт, команды, конфигурацию, YAML,
Dockerfile, Helm chart или SQL, выдай полный готовый результат почти без
пояснений. Не переводи имена переменных, API, JSON-поля, пути, команды и код.
```

Для медицинского judge поверх него добавляется доменный `system`, но базовый prompt
должен оставаться первым слоем: русский язык и запрет переводить API/JSON-поля полезны
для стабильного structured output.

Сессия:

```python
def create_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    session.headers.update(
        {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        }
    )
    return session
```

Требования к сессии:

- `trust_env = False` сохраняем: клиент не должен внезапно подхватить системные proxy/env
  настройки ноутбука или окружения;
- `Authorization` всегда `Bearer`;
- `Content-Type` всегда `application/json`;
- глобальный `SESSION` допустим для простого клиента, но в продуктовом provider-е лучше
  хранить session внутри экземпляра `VllmProvider`, чтобы тесты могли создавать несколько
  клиентов с разными base URL.

`list_models()`:

```python
GET {BASE_URL}/models
timeout=(5, 30)
```

Ожидаемый ответ:

```json
{
  "data": [
    {"id": "model-name"}
  ]
}
```

Алгоритм:

- сделать `SESSION.get(f"{BASE_URL}/models", timeout=(5, 30))`;
- вызвать `response.raise_for_status()`;
- взять `item["id"]` для всех элементов `response.json().get("data", [])`, где `id`
  непустой;
- если список пустой, поднять `RuntimeError("vLLM не вернул ни одной модели")`;
- вернуть `list[str]`;
- в продуктовой реализации желательно кешировать результат на время процесса, потому что
  `chat(model=None)` иначе будет ходить в `/models` перед каждым запросом.

`normalize_messages(messages)`:

- принимает `list[dict[str, str]]`;
- делает копии словарей, чтобы не мутировать входной список;
- если первый message имеет `role == "system"`, заменяет его на system message:
  - `DEFAULT_SYSTEM_PROMPT`;
  - пустая строка;
  - исходный system content;
- если первого system message нет, вставляет default system prompt в начало;
- все остальные сообщения сохраняет как есть;
- роли ожидаются OpenAI-style: `system`, `user`, `assistant`.

Это нужно, чтобы доменные prompts могли передавать свой `system`, но при этом общий
контракт "отвечай по-русски, не переводи JSON/API/код" не терялся.

`chat(messages, model=None, temperature=0.0, max_tokens=16384)`:

- `selected_model = model or list_models()[0]`;
- payload:

```json
{
  "model": "selected_model",
  "messages": ["normalized messages"],
  "temperature": 0.0,
  "max_tokens": 16384
}
```

- endpoint: `POST {BASE_URL}/chat/completions`;
- timeout: `(10, 900)`;
- после ответа:
  - измерить elapsed через `time.perf_counter()`;
  - вызвать `response.raise_for_status()`;
  - распарсить `response.json()`;
  - достать `data["choices"][0]["message"]["content"]`;
  - если структура неожиданная, поднять `RuntimeError(f"Неожиданный ответ vLLM: {data}")`.

Возвращаемый dict:

```python
{
    "model": selected_model,
    "content": content,
    "usage": data.get("usage", {}) or {},
    "elapsed_seconds": round(elapsed, 3),
    "raw": data,
}
```

Для интеграции в существующий код это маппится так:

- `generate(...)` возвращает `(result["content"].strip(), result["elapsed_seconds"] * 1000)`;
- `json(...)` вызывает `generate(...)`, затем `json.loads(content)`;
- `usage` и `raw` пока можно хранить в trace/debug, но не обязательно прокидывать в
  `Defect`;
- `elapsed_seconds` полезно логировать в RAG trace.

В текущем примере есть debug `print(...)`:

- `GET {BASE_URL}/models`;
- `Модели: [...]`;
- `POST {BASE_URL}/chat/completions model=... max_tokens=...`;
- `Ответ получен за ... сек.`;
- `LLM_BASE_URL = ...`;
- `LLM_API_KEY задан = ...`;
- время чтения env.

В продуктовой реализации лучше сделать это через `logging` или флаг verbose, чтобы
обычный backend не писал секреты и шум в stdout. Значение `LLM_API_KEY` никогда не
логировать, только boolean "задан/не задан".

Системный промпт можно нормализовать так же, как в готовом интерфейсе:

- всегда отвечать на русском;
- не переводить имена переменных, API, JSON-поля, пути, команды и код.

#### Сохранение совместимости

Для остального кода `VllmProvider.generate(prompt, system=...)` должен выглядеть как
старый Ollama-клиент:

```python
messages = []
if system:
    messages.append({"role": "system", "content": system})
messages.append({"role": "user", "content": prompt})
result = chat(messages, model=model, temperature=temperature, max_tokens=max_tokens)
return result["content"], result["elapsed_seconds"] * 1000
```

`VllmProvider.json(...)`:

- если сервер поддерживает JSON mode/structured output - использовать его;
- если не поддерживает - добавлять в prompt требование вернуть только JSON по схеме;
- затем парсить `json.loads`;
- при обрыве использовать текущую salvage-логику.

`VllmProvider.embed(...)`:

- если есть удаленный `/embeddings` - использовать его;
- если нет - делегировать локальному Ollama embedding provider-у;
- если локальный embedding provider недоступен - retrieval деградирует до BM25/exact
  channel, но детектор не должен падать.

Это отдельная небольшая задача, не часть пересборки индекса.

### Будущие smoke tests

Сейчас API не проверяем. Этот блок - runbook на момент, когда будут доступны
`LLM_BASE_URL` и `LLM_API_KEY`.

Проверка env:

```bash
LLM_BASE_URL=https://REMOTE/v1 \
LLM_API_KEY=... \
BEGOOD_LLM_PROVIDER=vllm \
uv run python -c "import os, time; t=time.perf_counter(); print('LLM_BASE_URL =', os.environ.get('LLM_BASE_URL')); print('LLM_API_KEY задан =', bool(os.environ.get('LLM_API_KEY'))); print(f'Чтение ENV: {(time.perf_counter()-t)*1000:.3f} мс')"
```

Проверка списка моделей:

```bash
LLM_BASE_URL=https://REMOTE/v1 \
LLM_API_KEY=... \
BEGOOD_LLM_PROVIDER=vllm \
uv run python -c "from protocol_quality.heavy import llm_client; print(llm_client.list_models())"
```

Проверка chat:

```bash
LLM_BASE_URL=https://REMOTE/v1 \
LLM_API_KEY=... \
BEGOOD_LLM_PROVIDER=vllm \
BEGOOD_HEAVY_MODEL=MODEL_NAME \
uv run python - <<'PY'
from protocol_quality.heavy import llm_client
from protocol_quality.heavy.llm_client import session

with session(model=llm_client.heavy_model()) as client:
    answer, ms = client.generate(
        "Проверка подключения. Ответь только словом ОК.",
        system="Ответь на русском языке только словом ОК.",
        max_tokens=32,
    )
    print(answer, round(ms))
PY
```

Минимальная проверка:

- модель отвечает на короткий вопрос;
- `GET /models` возвращает модель 35B;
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
- `defect_scopes`: `train_defects`, `full_defects`;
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

Секции ГРЛС должны иметь достаточно точный `section_kind`, чтобы scope мог отсечь их
до dense search:

- `drug_indications`;
- `drug_contraindications`;
- `drug_cautions`;
- `drug_interactions`;
- `drug_dosage`;
- `drug_age_limits`;
- `drug_duration`.

Для `index_semantic_train` не включать `drug_contraindications`, `drug_cautions` и
`drug_interactions`, пока соответствующих дефектов нет в train scope. `drug_dosage`
включать только для маршрута D24, если эксперимент действительно проверяет не только
наличие, но и корректность указанной дозы.

## 7. Query planning

Ответственный агент: `Query Planner Agent`.

Цель: для каждого вопроса к RAG создавать не один общий запрос, а пакет семантических
запросов.

### Query bundle

Для одного дефекта строить:

- `defect_scope`: активный режим;
- `clinical_query`: смысловой запрос;
- `keyword_query`: точные якоря;
- `negative_query`: что не должно попасть;
- `source_filter`: тип документа, популяция, секция;
- `expected_chunk_types`: какие типы чанков нужны.

Пример для D02:

```json
{
  "defect_code": "D02",
  "defect_scope": "train_defects",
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

### Scope-aware planning

Порядок планирования должен быть строгим:

1. Загрузить `DefectScope`.
2. Отфильтровать словарь до допустимых кодов.
3. Построить кандидатов только для этих кодов.
4. Для каждого кандидата загрузить route profile.
5. Не создавать query, если route равен `structural_only`.
6. Для `rag_required`/`rag_optional` выбрать разрешенные источники и секции.
7. Выполнить retrieval с hard filters по scope, популяции и section kind.

Пример различия запросов:

```json
{
  "scope": "train_defects",
  "defect_code": "D24",
  "route": "structural_only",
  "rag_queries": []
}
```

```json
{
  "scope": "full_defects",
  "defect_code": "D18",
  "route": "rag_required",
  "clinical_query": "противопоказан ли назначенный препарат этому пациенту",
  "filters": {
    "doc_type": ["грлс"],
    "drug": ["from_protocol"],
    "section_kind": [
      "drug_contraindications",
      "drug_age_limits",
      "drug_cautions"
    ]
  }
}
```

Если код не входит в scope, planner должен вернуть машинно различимый статус
`out_of_scope`, а не пустой результат поиска. Это важно для трассировки: будет понятно,
что проверка намеренно не запускалась, а не сломалась.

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

- только из активного `DefectScope`;
- по пустым разделам и простым правилам;
- по признакам текста;
- по routes;
- по retrieval evidence.

35B получает не 64 дефекта сразу, а 3-10 релевантных кандидатов.

Для `train_defects` enum допустимых кодов строится из
`data/knowledge/defect_scopes/train_defects.json`. Для `full_defects` - из
`data/dictionary.json`. Ответ с кодом вне enum считается ошибкой контракта и не
преобразуется в дефект.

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
- `data/knowledge/defect_scopes/train_defects.json` - воспроизводимый train scope;
- `data/knowledge/defect_routes.json` - маршруты и источники по коду и scope;
- `data/knowledge/semantic_chunks.jsonl` - опциональный промежуточный слой;
- `data/knowledge/index_semantic_train/` - slim index для train scope;
- `data/knowledge/index_semantic_full/` - полный экспериментальный индекс.

### Почему отдельные semantic indexes

Чтобы не ломать текущий рабочий индекс и можно было сравнить:

- current index;
- semantic train index;
- semantic full index;
- semantic index with fact chunks;
- semantic index with rerank.

Если эксперимент удастся, потом можно будет заменить дефолтный `data/knowledge/index/`.

## 11. Порядок работ

### Спринт 1. Remote 35B smoke

1. Получить URL, имя модели и способ авторизации.
2. Проверить `GET /models`.
3. Проверить generate.
4. Проверить JSON schema.
5. Проверить длинный medical prompt.
6. Зафиксировать latency и стабильность.

Гейт: модель стабильно отвечает JSON-ом и не требует ручных правок ответов.

### Спринт 2. Semantic chunking MVP

1. Собрать и зафиксировать `train_defects.json`.
2. Создать `defect_routes.json` и проверить, что все 28 train-кодов имеют route.
3. Очистить КР от библиографии/оглавления.
4. Добавить `section_kind` и `defect_scopes`.
5. Создать первые semantic fact chunks:
   - диагноз морфологический;
   - гистология/биопсия;
   - H. pylori;
   - adult/children ICD;
   - тревожные симптомы детей;
   - стандартные исследования;
   - базовые схемы терапии.
6. Собрать `index_semantic_train` и `index_semantic_full`.
7. Прогнать 20 smoke queries в каждом scope.

Гейт: diagnosis queries достают правильные клинические фрагменты в top-3; в
`train_defects` нет full-only drug sections.

### Спринт 3. Retrieval benchmark

1. Создать `gold_queries.jsonl`.
2. Реализовать или временно собрать evaluation script.
3. Сравнить:
   - current index;
   - semantic train source-only;
   - semantic train + fact chunks;
   - semantic full + fact chunks;
   - semantic train/full + rerank.
4. Выбрать лучшую конфигурацию.

Гейт: semantic retrieval явно лучше current retrieval по
hit@3/noise/wrong_population/out_of_scope.

### Спринт 4. 35B judge over evidence packs

1. Сделать prompt для candidate defects.
2. Сделать evidence pack.
3. Прогнать 40 train-протоколов:
   - current index + 9B;
   - current index + 35B;
   - semantic train index + 9B;
   - semantic train index + 35B.
4. Разобрать FP по красным дефектам.
5. Отдельно прогнать full-scope smoke-набор, не смешивая его с train F1.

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
BEGOOD_DEFECT_SCOPE=train_defects \
uv run python scripts/eval_compare.py --file data/dataset/dataset.xlsx --split train --limit 40 --light light-core --heavy rag-heavy
```

Remote 35B на текущем индексе:

```bash
LLM_BASE_URL=https://REMOTE/v1 \
LLM_API_KEY=... \
BEGOOD_LLM_PROVIDER=vllm \
BEGOOD_EMBED_PROVIDER=ollama \
BEGOOD_HEAVY_MODEL=MODEL_NAME \
BEGOOD_DEFECT_SCOPE=train_defects \
uv run python scripts/eval_compare.py --file data/dataset/dataset.xlsx --split train --limit 40 --light light-core --heavy rag-heavy
```

Пересборка экспериментального индекса должна быть отдельной командой, например:

```bash
uv run python scripts/build_semantic_rag_index.py \
  --scope train_defects \
  --out data/knowledge/index_semantic_train

uv run python scripts/build_semantic_rag_index.py \
  --scope full_defects \
  --out data/knowledge/index_semantic_full
```

Запуск с semantic index лучше сделать через env:

```bash
BEGOOD_RAG_INDEX_DIR=data/knowledge/index_semantic \
LLM_BASE_URL=https://REMOTE/v1 \
LLM_API_KEY=... \
BEGOOD_LLM_PROVIDER=vllm \
BEGOOD_EMBED_PROVIDER=ollama \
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

Удаленный сервер работает не как Ollama, а как vLLM/OpenAI-compatible chat API.
Главный риск - случайно смешать два жизненных цикла: локальный Ollama должен стартовать и
качать модели, а удаленный vLLM - нет.

Митигация:

- сделать thin provider interface;
- `OllamaProvider`;
- `VllmProvider`;
- общий метод `generate_json`;
- общий публичный контракт `Client.generate/json/embed`;
- `BEGOOD_LLM_PROVIDER=ollama|vllm`;
- `BEGOOD_EMBED_PROVIDER=ollama|vllm`;
- для `vllm` не вызывать `ollama serve` и `ollama pull`;
- embeddings держать отдельным provider-ом, потому что chat-completions API может не
  иметь `/embeddings`.

## 15. Definition of Done

Эксперимент завершен, когда есть:

- smoke report по remote 35B;
- воспроизводимый `train_defects.json` с 28 кодами и fingerprint датасета;
- route coverage report для обоих scopes;
- semantic corpus inventory;
- experimental `index_semantic_train` и `index_semantic_full`;
- retrieval benchmark до/после;
- доказательство `out_of_scope@k = 0` для train retrieval;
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
