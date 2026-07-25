# План действий по улучшению RAG-системы

Дата: 2026-07-25.

Документ для работы агентов. Он продолжает аудит из
`rag_diagnosis_data_audit.md` и переводит выводы аудита в конкретный порядок работ.

Ключевая мысль: RAG не должен просто приносить "похожие документы". Он должен приносить
короткие проверяемые доказательства под конкретный дефект протокола: код МКБ, критерий
обоснования диагноза, обязательное исследование, возрастное ограничение, схему терапии,
противопоказание или взаимодействие.

## 0. Текущее состояние и проблема

### Что уже есть

- Корпус знаний лежит в `data/knowledge/`:
  - взрослые КР: `clinical_recommendations/КР708_2.pdf`;
  - детские КР: `clinical_recommendations/КР837_1.pdf`;
  - стандарт медпомощи: `standards/standard_gastritis_adults.pdf`;
  - структурированный стандарт: `standard_gastritis.json`;
  - инструкции ГРЛС: `drugs/*.pdf`.
- RAG-код находится в `protocol_quality/rag/`.
- Индекс хранится как производный артефакт в `data/knowledge/index/`.
- Основные модули:
  - `ingest.py` - PDF/OCR -> чанки;
  - `index.py` - сборка/загрузка индекса;
  - `retrieve.py` - hybrid dense + BM25 + RRF;
  - `standard_rules.py` - правила по стандарту;
  - `cr_rules.py` - правила по клиническим рекомендациям;
  - `grls_rag.py` - RAG по инструкциям ГРЛС;
  - `clinical_rag.py` - RAG по КР + LLM-судья;
  - `engines.py` - композиты `light-plus`, `light-core`, `rag-heavy`.
- На последней проверке индекс собирался в `1370` чанков:
  - КР: `892`;
  - ГРЛС: `457`;
  - стандарт: `21`.

### Главная проблема

Текущий retrieval полезен только эпизодически, потому что он ищет в корпусе слишком
общо. В результате в top-k могут попадать фрагменты библиографии, общие описания,
чужая возрастная популяция или фрагменты не из того раздела документа.

Нужно перейти от режима "найди что-нибудь про гастрит" к режиму:

1. определить тип дефекта;
2. выбрать нужный источник знания;
3. построить узкий запрос;
4. отфильтровать корпус до правильной популяции/типа документа/секции;
5. вернуть короткое доказательство;
6. выпускать дефект только если доказательство достаточно сильное.

## 1. Целевое устройство

Целевая система должна состоять из двух слоев.

### Слой A. Fact registry

Для стабильных закрытых фактов RAG не нужен. Их надо хранить структурированно:

- допустимые коды МКБ для взрослых и детей;
- соответствие формулировок диагнозов кодам `K29.x`;
- классификационные оси диагноза;
- критерии морфологического подтверждения гастрита;
- обязательные услуги из стандарта;
- возрастные ограничения препаратов;
- эталонные дозировки/кратности/длительности схем.

Результат слоя: быстрые правила и чек-листы с понятным объяснением.

### Слой B. Evidence retrieval

RAG нужен там, где:

- корпус открытый и растущий, например инструкции ГРЛС;
- требуется клиническое суждение, например "обоснован ли диагноз";
- врачу нужно показать цитату-основание.

Результат слоя: короткие фрагменты с `doc_id`, `doc_type`, `population`, `section`,
`text`, `score`, ранги dense/BM25 и reason why this hit was selected.

## 2. Принципы реализации

- Precision важнее recall: ложное обвинение врача дороже пропуска.
- Отсутствие доказательства в RAG означает "молчим", а не "выдумываем дефект".
- Для D02/D10 нельзя делать жесткое правило "нет гистологии в протоколе -> дефект":
  гистология может быть в другом визите или приложении.
- Стандарт медпомощи использовать как структурированный перечень, а не как длинный
  текст для LLM.
- Для детей и взрослых retrieval должен расходиться до ранжирования.
- Любой LLM-вывод должен иметь цитату из протокола и цитату/фрагмент из источника.
- По каждому изменению индекса нужен retrieval-бенчмарк, а не только продуктовый F1.

## 3. Фаза 1. Корпус и очистка чанков

Ответственный агент: `Corpus Agent`.

Цель: сделать так, чтобы индекс содержал клинические фрагменты, а не шум PDF.

### Задачи

- Провести инвентаризацию корпуса:
  - список файлов;
  - тип документа;
  - число страниц;
  - текстовый слой или OCR;
  - количество символов;
  - количество чанков;
  - доля пустых/коротких/мусорных чанков.
- Сохранить отчет в `docs/rag_corpus_inventory.md`.
- Добавить правила очистки текста на уровне ingest:
  - убрать библиографию и список литературы из КР;
  - убрать оглавление, колонтитулы, номера страниц;
  - нормализовать переносы строк и дефисы;
  - нормализовать `H. pylori`, `Helicobacter pylori`, `НР`, `HP`;
  - нормализовать `13C`, `13С`, `13 C`, `13 С`;
  - нормализовать `OLGA`, `OLGIM`;
  - убрать OCR-мусор из инструкций ГРЛС.
- Разметить секции более явно:
  - `diagnosis`;
  - `classification`;
  - `complaints`;
  - `anamnesis`;
  - `examination`;
  - `labs`;
  - `instrumental`;
  - `treatment`;
  - `contraindications`;
  - `interactions`;
  - `dosage`;
  - `bibliography/noise`.
- Для КР выделять не только raw heading, но и `section_kind`.
- Для ГРЛС держать канонические секции:
  - `Показания`;
  - `Противопоказания`;
  - `С осторожностью`;
  - `Взаимодействие`;
  - `Способ применения и дозы`;
  - `Особые указания`.
- Сделать чанкинг разным для типов документов:
  - КР: секция + окно 500-800 символов с overlap;
  - стандарт: один факт/строка таблицы = один атомарный чанк;
  - ГРЛС: секция инструкции + окно 400-700 символов.

### Файлы-кандидаты

- `protocol_quality/rag/ingest.py`
- `protocol_quality/rag/schema.py`
- `tests/test_rag_infra.py`
- `tests/test_rag_modules.py`

### Acceptance criteria

- Запросы по диагнозу больше не возвращают библиографию в top-5.
- Для adult-запроса по диагнозу не возвращается детская КР, если явно указан взрослый.
- Для pediatric-запроса не возвращается взрослая КР, если явно указан ребенок.
- Фрагменты стандарта стали атомарными: один чанк = одна услуга/препарат/частота.
- После пересборки индекс загружается без ошибок через `index.load()`.

## 4. Фаза 2. Структурированный fact registry

Ответственный агент: `Facts Agent`.

Цель: вынести устойчивые клинические факты из RAG в машинные таблицы.

### Что нужно извлечь

#### Диагноз и МКБ

- Взрослые:
  - `K29.0` - острый геморрагический/эрозивный гастрит с кровотечением;
  - `K29.1` - другие острые гастриты;
  - `K29.2` - алкогольный гастрит;
  - `K29.3` - хронический поверхностный гастрит;
  - `K29.4` - хронический атрофический гастрит;
  - `K29.5` - хронический гастрит неуточненный;
  - `K29.6` - другие гастриты;
  - `K29.7` - гастрит неуточненный;
  - `K29.8` - дуоденит;
  - `K29.9` - гастродуоденит неуточненный;
  - `K31.8` - другие уточненные болезни желудка и ДПК.
- Дети:
  - есть `K29.0`, `K29.1`, `K29.3`-`K29.9`, `K31.8`;
  - `K29.2` в детской КР не указан, это отдельный population-факт.

#### Классификационные оси

- Этиология: `H. pylori`, аутоиммунный, лекарственный, алкогольный, химический,
  билиарный рефлюкс.
- Топография: антральный, фундальный, тело желудка, пангастрит, гастродуоденит.
- Морфология: поверхностный, атрофический, эрозивный, метаплазия, дисплазия.
- Стадирование: `OLGA`, `OLGIM`.
- Детские периоды: обострение, неполная ремиссия, полная ремиссия,
  клинико-эндоскопическая ремиссия.

#### Обоснование диагноза

- Хронический гастрит является морфологическим диагнозом.
- Сильные основания:
  - гистология биоптата;
  - ЭГДС с биопсией;
  - признаки атрофии/метаплазии/дисплазии;
  - подтверждение `H. pylori`.
- Взрослая КР: биоптаты по модифицированной Сиднейской системе.
- Детская КР: ЭГДС и биопсия по показаниям, особенно при симптомах тревоги.

#### Стандарт медпомощи

- ОАК: `B03.016.002`, частота `0.77`.
- Гистология биоптата: `A08.16.002`, частота `0.72`.
- 13C-уреазный дыхательный тест: `A07.16.006`, частота `0.56`.
- ЭГДС: `A03.16.001`, частота `0.76`.
- Биопсия желудка при эндоскопии: `A11.16.002`, частота `0.72`.
- Препараты: ИПП, висмут, ребамипид, прокинетики, амоксициллин, кларитромицин,
  метронидазол.

#### Педиатрические симптомы тревоги

- дисфагия/одинофагия;
- постоянная рвота;
- признаки ЖК-кровотечения;
- мелена;
- потеря массы;
- задержка роста или полового созревания;
- необъяснимая лихорадка;
- хроническая диарея;
- семейный анамнез ВЗК, целиакии, язвенной болезни, рака желудка.

### Рекомендуемый формат артефактов

- `data/knowledge/facts/diagnosis_icd.json`
- `data/knowledge/facts/clinical_axes.json`
- `data/knowledge/facts/diagnostic_evidence.json`
- `data/knowledge/facts/pediatric_alarm_symptoms.json`
- `data/knowledge/facts/treatment_regimens.json`

Если не хочется плодить файлы, можно начать с одного:

- `data/knowledge/facts/gastritis_facts.json`

### Acceptance criteria

- Каждый факт имеет источник: `doc_id`, раздел, страница или section heading.
- Для каждого факта есть короткий machine key, например `adult.icd.K29.4`.
- Правила могут использовать факты без запуска RAG.
- Факты покрывают минимум все train-visible дефекты, где документы реально помогают:
  `D02`, `D03`, `D04`, `D10`, `D13`, `D16`, `D18`, `D20`, `D24`, `D26`, `D27`,
  `D32`, `D33`, `D42`, `D46`, `D48`, `D52`, `D53`, `D54`, `D57`, `D60`.

## 5. Фаза 3. Defect routing

Ответственный агент: `Routing Agent`.

Цель: для каждого дефекта определить, нужен ли RAG, правило или LLM-судья.

### Таблица маршрутизации

Создать файл:

- `data/knowledge/rag_routes.json`

Рекомендуемая структура записи:

```json
{
  "code": "D02",
  "method": "clinical_rag_judge",
  "doc_types": ["кр"],
  "population": "from_protocol_age",
  "section_kinds": ["diagnosis", "instrumental", "labs"],
  "query_template": "критерии установления диагноза гастрит морфологический гистология биопсия H. pylori",
  "requires_protocol_fields": ["main_diagnosis", "complaints", "anamnesis", "examination", "lab", "instrumental"],
  "min_confidence": "high",
  "emit_as": "suspicion"
}
```

### Группы дефектов

#### Правила без RAG

- Пустые разделы: `D09`, `D11`, `D34`, `D41`, `D48`, `D53`, `D58`.
- МКБ и структура диагноза: `D03`, `D04`, `D06`, частично `D08`.
- Сокращения: `D05`, `D39`, `D50`, `D61`.
- Закрытые перечни стандарта: `D52`, `D54`, `D57`, частично `D16`.
- Детские возрастные ограничения: часть `D18`.

#### RAG + правила

- `D13`: взаимодействия, противопоказанные пары, инструкции ГРЛС.
- Взрослый `D18`: противопоказания по инструкции, если препарат есть в корпусе.

#### RAG + LLM-судья

- `D02`: диагноз не обоснован.
- `D10`: диагноз частично обоснован.
- `D60`: жалобы недостаточно детализированы.
- Потенциально: `D42`, `D43`, `D46`, если надо оценивать полноту анамнеза не только
  чек-листом.

#### LLM без внешнего знания, низкий приоритет

- `D07`, `D19`, `D38`, `D40`, `D44`, `D47`, `D59`.

### Acceptance criteria

- У каждого train-visible кода есть маршрут.
- У каждого absent-from-train кода есть хотя бы предварительный маршрут или явная
  пометка `unsupported_until_validated`.
- Для D02/D10 стоит `emit_as = suspicion`.
- Для каждого RAG-маршрута есть список допустимых `doc_type` и `section_kind`.

## 6. Фаза 4. Retrieval evaluation

Ответственный агент: `Evaluation Agent`.

Цель: мерить качество retrieval отдельно от качества детектора.

### Gold-набор запросов

Создать:

- `data/knowledge/rag_eval/gold_queries.jsonl`

Одна строка:

```json
{
  "id": "diag-adult-morphology-001",
  "defect_code": "D02",
  "query": "критерии установления диагноза хронический гастрит гистология биопсия",
  "filters": {"doc_type": "кр", "population": "adults", "section_kind": ["diagnosis"]},
  "must_contain_any": ["морфолог", "гистолог", "биопс"],
  "must_not_doc_sections": ["Список литературы", "Библиография"],
  "gold_doc_ids": ["КР708_2"]
}
```

### Минимальный набор запросов

Сделать минимум `80` gold-запросов:

- `15` по adult diagnosis/evidence;
- `15` по pediatric diagnosis/evidence;
- `10` по МКБ и классификации;
- `10` по лабораторным и инструментальным исследованиям;
- `10` по терапии и длительности;
- `10` по противопоказаниям/взаимодействиям;
- `10` hard negatives:
  - adult query не должен доставать pediatric;
  - pediatric query не должен доставать adult-only fact;
  - query по диагнозу не должен доставать ГРЛС;
  - query по взаимодействию не должен доставать стандарт.

### Метрики retrieval

- `hit@1`: в первом фрагменте есть нужный факт.
- `hit@3`: нужный факт есть в top-3.
- `mrr`: насколько высоко первый релевантный фрагмент.
- `noise@5`: доля top-5 из bibliography/noise.
- `wrong_population@5`: доля top-5 из неправильной возрастной популяции.
- `wrong_doc_type@5`: доля top-5 из неправильного типа документа.

### Acceptance criteria

- `hit@3 >= 0.85` на gold-наборе.
- `noise@5 = 0` для diagnosis-запросов.
- `wrong_population@5 = 0` для запросов с population-фильтром.
- Hybrid retrieval лучше или равен каждому отдельному каналу:
  - `hybrid hit@3 >= dense hit@3`;
  - `hybrid hit@3 >= bm25 hit@3`.

### Файлы-кандидаты

- Новый скрипт: `scripts/evaluate_rag_retrieval.py`
- Новый набор: `data/knowledge/rag_eval/gold_queries.jsonl`
- Отчет: `docs/rag_retrieval_benchmark.md`

## 7. Фаза 5. Пересборка индекса

Ответственный агент: `Index Agent`.

Цель: собрать индекс, который достает актуальные документы под маршруты, а не общий шум.

### Команды

Проверка ingest:

```bash
uv run python -c "from protocol_quality.rag import ingest; chunks = ingest.ingest_all(); print(len(chunks)); print({t: sum(c.doc_type == t for c in chunks) for t in ['кр', 'стандарт', 'грлс']})"
```

Явная пересборка индекса:

```bash
uv run python -c "from protocol_quality.rag import index; idx = index.build(); print(len(idx), idx.vectors.shape)"
```

Проверка свежести:

```bash
uv run python -c "from protocol_quality.rag import index; print(index.is_current())"
```

Smoke retrieval:

```bash
uv run python -c "from protocol_quality.rag import index; from protocol_quality.rag.retrieve import Retriever; r = Retriever(index.load()); hits = r.retrieve('критерии установления диагноза гастрит гистология H. pylori', doc_type='кр', population='adults', k=5); print([(h.chunk.doc_id, h.chunk.section, h.dense_rank, h.sparse_rank, h.chunk.text[:120]) for h in hits])"
```

### Что менять в индексе

- Добавить в `Chunk` поля:
  - `section_kind`;
  - `page_start`;
  - `page_end`;
  - `source_path`;
  - `is_noise`;
  - возможно `fact_key`.
- Сделать synthetic fact chunks:
  - короткие атомарные карточки фактов из fact registry;
  - отдельный `doc_type = "fact"` или `doc_type = "стандарт"` с `section_kind = "fact"`;
  - они должны ранжироваться выше длинных PDF-кусков.
- В retrieval добавить boosts/penalties:
  - boost exact code match: `K29.4`, `A03.16.001`, `A08.16.002`;
  - boost section_kind match;
  - penalty `is_noise`;
  - penalty wrong population, лучше вообще фильтровать до ранжирования.
- Проверить, нужен ли reranker:
  - сначала hybrid + filters + fact chunks;
  - если hit@3 ниже порога, добавить локальный reranker или LLM-lite rerank только для
    top-10.

### Acceptance criteria

- Индекс пересобирается одной командой.
- `manifest.json` меняется при изменении корпуса, модели эмбеддинга или параметров
  чанкинга.
- Retrieval benchmark проходит пороги из фазы 4.
- Smoke-запросы возвращают клинические разделы, а не библиографию.

## 8. Фаза 6. Интеграция RAG в детекторы

Ответственный агент: `Integration Agent`.

Цель: сделать так, чтобы детекторы вызывали retrieval только там, где он нужен.

### Задачи

- В `clinical_rag.py` заменить hardcoded target queries на маршруты из
  `rag_routes.json`.
- В `grls_rag.py` использовать section_kind и drug-фильтр, а не только raw section.
- В `heavy/llm_engine.py` подавать заземление только по релевантному route.
- В `engines.py` сохранить разделение владельцев кодов:
  - правила владеют deterministic-кодами;
  - `clinical_rag` владеет D02/D10/D60;
  - `grls_rag` владеет D13 и частью D18;
  - общий LLM не должен дублировать RAG-коды.
- Добавить trace-объект для каждого RAG-решения:
  - query;
  - filters;
  - top hits;
  - selected evidence;
  - dense_rank/sparse_rank;
  - model verdict;
  - confidence;
  - reason for suppression, если дефект не выпущен.

### Acceptance criteria

- Если retrieval пустой, детектор молчит.
- Если LLM не дал цитату, дефект не выпускается.
- Если confidence ниже порога, дефект не выпускается.
- В UI/ответе дефекта есть понятная цитата-основание.
- Дубли одного кода из разных тяжелых модулей удаляются.

## 9. Фаза 7. Продуктовые метрики

Ответственный агент: `Benchmark Agent`.

Цель: доказать, что новый RAG улучшает систему, а не просто выглядит умнее.

### Основные команды

Быстрый light baseline:

```bash
uv run python scripts/evaluate_train.py --split train --per-detector
```

Сравнение движков:

```bash
uv run python scripts/eval_compare.py --file data/dataset/dataset.xlsx --split train --light light-plus --candidate-light light-core
```

Тяжелый режим на малой выборке:

```bash
uv run python scripts/eval_compare.py --file data/dataset/dataset.xlsx --split train --limit 40 --light light-core --heavy rag-heavy
```

Полный regression:

```bash
uv run pytest
```

### Что измерять

- Product-level:
  - precision/recall/F1 по дефектам;
  - TP/FP/FN;
  - status accuracy;
  - MAE балла;
  - level accuracy.
- Retrieval-level:
  - hit@1;
  - hit@3;
  - MRR;
  - noise@5;
  - wrong_population@5.
- Per-code:
  - отдельно смотреть `D02`, `D10`, `D13`, `D18`, `D52`, `D54`, `D57`, `D60`.
- Manual:
  - 9 reference-протоколов отдельно прочитать и описать qualitative outcome.

### Acceptance criteria

- На train не растет FP по красным дефектам без явной причины.
- Для D02 precision должен быть особенно высоким; сомнительные случаи лучше пропускать.
- На reference не должно быть грубых ложных обвинений по диагнозу.
- Retrieval benchmark проходит пороги до запуска тяжелого LLM-бенчмарка.
- В `docs/rag_retrieval_benchmark.md` есть таблица до/после.
- В `docs/rag_product_metrics.md` есть таблица до/после.

## 10. Фаза 8. Наблюдаемость и отладка

Ответственный агент: `Observability Agent`.

Цель: когда RAG ошибается, должно быть понятно почему.

### Задачи

- Добавить trace export для одного протокола:
  - входные поля протокола;
  - выбранные routes;
  - запросы;
  - top-k;
  - выбранные evidence;
  - финальные дефекты;
  - подавленные кандидаты.
- Генерировать Markdown trace по примеру:
  - `docs/rag_trace_train_protocol_595.md`;
  - `docs/rag_trace_real_protocol_2.md`.
- Сделать CLI:

```bash
uv run python scripts/trace_rag_protocol.py --file data/dataset/dataset.xlsx --id 595 --out docs/rag_trace_train_protocol_595.md
```

### Acceptance criteria

- Для любого спорного дефекта можно увидеть, какой фрагмент документа его породил.
- Для любого пропуска можно увидеть, retrieval был пустой или LLM подавил дефект.
- Trace не требует ручного дебага в Python.

## 11. Порядок работ по спринтам

### Спринт 1. Стабилизировать корпус и retrieval

1. Сделать corpus inventory.
2. Убрать bibliography/noise.
3. Добавить `section_kind`.
4. Сделать `gold_queries.jsonl`.
5. Сделать `evaluate_rag_retrieval.py`.
6. Пересобрать индекс.
7. Получить первый `docs/rag_retrieval_benchmark.md`.

Гейт: retrieval hit@3 >= 0.75, noise@5 = 0 на diagnosis-запросах.

### Спринт 2. Fact registry и routes

1. Создать `gastritis_facts.json`.
2. Создать `rag_routes.json`.
3. Подключить routes к `clinical_rag`.
4. Подключить section_kind к `grls_rag`.
5. Добавить unit tests на маршруты и фильтры.

Гейт: у всех 28 train-visible дефектов есть route/method.

### Спринт 3. Clinical RAG с порогами

1. Переписать D02/D10 judge на route-driven evidence.
2. Добавить "no evidence -> no defect".
3. Добавить confidence thresholds.
4. Добавить trace для suppressed decisions.
5. Прогнать 40-80 train cases с heavy.

Гейт: нет шквала D02 на протоколах, где просто нет гистологии в текущем разделе.

### Спринт 4. GRLS и препараты

1. Улучшить OCR-секции ГРЛС.
2. Проверить drug normalization.
3. Добавить fact/rag tests для противопоказаний и взаимодействий.
4. Расширить корпус инструкций, если есть новые PDF.
5. Пересобрать индекс.

Гейт: неизвестный препарат дает пропуск, а не ложное обвинение.

### Спринт 5. Полная оценка и документация

1. Полный `uv run pytest`.
2. Product benchmark на train.
3. Retrieval benchmark на gold queries.
4. Reference-протоколы вручную.
5. Обновить `docs/rag_product_metrics.md`.
6. Обновить runbook запуска.

Гейт: зафиксировано решение go/no-go для включения `rag-heavy` в продуктовый путь.

## 12. Разделение задач между агентами

### Corpus Agent

Владеет:

- `ingest.py`;
- schema чанков;
- очистка PDF/OCR;
- corpus inventory;
- section_kind.

Сдает:

- `docs/rag_corpus_inventory.md`;
- тесты на отсутствие bibliography/noise;
- пересобранный индекс.

### Facts Agent

Владеет:

- fact registry;
- источники фактов;
- таблицы МКБ, диагностики, терапии, стандарта.

Сдает:

- `data/knowledge/facts/*.json`;
- tests на загрузку и consistency;
- source mapping для каждого факта.

### Routing Agent

Владеет:

- `rag_routes.json`;
- mapping defect -> method;
- query templates;
- filters.

Сдает:

- route coverage report по всем 64 дефектам;
- route coverage по 28 train-visible дефектам;
- tests на D02/D13/D18/D60 routes.

### Retrieval Agent

Владеет:

- `retrieve.py`;
- rank fusion;
- section/population filters;
- optional reranker;
- synthetic fact chunks.

Сдает:

- `scripts/evaluate_rag_retrieval.py`;
- `docs/rag_retrieval_benchmark.md`;
- сравнение dense vs BM25 vs hybrid.

### Clinical Judge Agent

Владеет:

- `clinical_rag.py`;
- prompts;
- thresholds;
- structured JSON verdicts;
- suppression policy.

Сдает:

- unit tests with fake client;
- trace examples;
- no-citation/no-confidence suppression tests.

### Product QA Agent

Владеет:

- `scripts/eval_compare.py` usage;
- train/reference замеры;
- regression;
- final go/no-go.

Сдает:

- `docs/rag_product_metrics.md`;
- список per-code regressions;
- рекомендации по включению engines/env vars.

## 13. Риски и как их снижать

### Риск: D02 начнет массово ложноположить

Меры:

- высокий confidence threshold;
- только suspicion;
- обязательная цитата;
- hard rule запрещен;
- отдельный manual review на reference.

### Риск: система переобучится на synthetic train

Меры:

- использовать augmented dataset;
- смотреть reference;
- не добавлять правила, основанные только на странном train-паттерне;
- отделять переносимые правила от намайненных.

### Риск: BM25 ловит точные слова, но не смысл

Меры:

- hybrid RRF;
- query expansion через маршруты;
- fact chunks;
- reranker только после измерения.

### Риск: dense retrieval приносит похожий, но чужой документ

Меры:

- фильтр по doc_type/population/section_kind до ранжирования;
- wrong_population@5 как обязательная метрика;
- hard negatives в gold-наборе.

### Риск: OCR ГРЛС ломает названия и секции

Меры:

- отдельные OCR smoke-tests;
- fallback drug name from filename;
- fuzzy section headers;
- unknown drug -> miss, not accusation.

## 14. Definition of Done для всей работы

Работу можно считать завершенной, когда выполнено все:

- есть очищенный индекс с section_kind и population-aware retrieval;
- есть fact registry для устойчивых фактов;
- есть route map для всех 64 дефектов;
- есть retrieval benchmark с gold queries;
- есть product benchmark до/после;
- D02/D10 выпускаются только как suspicion и только с доказательствами;
- неизвестные/непокрытые случаи не превращаются в ложные дефекты;
- `uv run pytest` проходит;
- агент может по одному trace-файлу объяснить, почему RAG выдал или не выдал дефект.

## 15. Что не делать

- Не начинать с промптинга LLM без улучшения retrieval.
- Не считать общий F1 достаточным доказательством качества RAG.
- Не смешивать взрослые и детские КР в одном retrieval без фильтра.
- Не индексировать библиографию как обычный клинический текст.
- Не превращать все 64 дефекта в RAG-задачи.
- Не выпускать дефекты без цитат и без закрытого словаря кодов.
- Не делать `rm -rf data/knowledge/index` частью обычного runbook; индекс можно
  перезаписать через `index.build()`.

