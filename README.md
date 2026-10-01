# Day 18 — RAG-пайплайн как FastAPI-сервис

## Обзор

Ручной скрипт Дня 16 умел отвечать на вопросы, но платформенной команде
нужен **эндпоинт**, который можно вызвать по HTTP, с понятной схемой
запроса и ответа и с пробой живости для балансировщика. Сегодня именно
это и делается — RAG-логика при этом не меняется ни на строчку.

```
Day 16                              Day 18
-------                             ------
python rag_pipeline.py              curl -X POST localhost:8000/query
      │                                      │
      ▼                                      ▼
 rag_answer_with_guard()              rag_answer_with_guard()   ← тот же код
      │                                      │
      ▼                                      ▼
   stdout + CSV                    HTTP 200 + JSON
```

Два эндпоинта, и ничего лишнего:

| Метод | Путь | Зачем | Код ответа |
|---|---|---|---|
| `GET` | `/health` | Проверка живости для балансировщика | `200 {"status":"ok"}` |
| `POST` | `/query` | RAG-запрос | `200` / `422` / `503` / `500` |

### Что изучим

| Упражнение | Тема | Файл |
|---|---|---|
| **Ex 0** | Разбиение Дня 16 на пакет `app/`, проверка импортов | `app/retriever.py`, `app/llm_client.py`, `app/rag.py` |
| **Ex 1** | Минимальное приложение с `/health`, Swagger UI | `app/main.py` |
| **Ex 2** | Схемы `QueryRequest` / `QueryResponse` на pydantic | `app/main.py` |
| **Ex 3** | `lifespan`: ретривер на старте, эндпоинт `/query` | `app/main.py` |
| **Ex 4** | Запуск под uvicorn + два аудит-критичных `curl` | — |
| **Ex 5** | Ошибки: 422 / 503 / 500, а не трейсбек | `app/main.py` |
| **Ex 6** | Сквозной тест `httpx` по сети | `test_service.py` |

### Зависимости

Всё живёт в окружении **`piscine2_w4`**, созданном на Дне 16. Новых пакетов
сегодня не нужно — `fastapi`, `uvicorn` и `httpx` были поставлены в anticipation
этого дня.

`requirements.txt` содержит **только прямые зависимости** — десять пакетов,
которые проект импортирует сам. Всё остальное (`chroma-hnswlib`, `onnxruntime`,
`kubernetes`, `opentelemetry`, `grpcio`, `posthog`, `transformers`, `fsspec`)
приходит транзитивно из `chromadb` и `sentence-transformers`.

> **Не ставьте зависимости в системный Python.** На этой машине в
> `Python311` уже живут `mlflow`, `datasets` и `databricks-sdk` от других
> задач. Установка туда даёт внятный, но бессмысленный вывод:
>
> ```text
> ERROR: pip's dependency resolver does not currently take into account
> all the packages that are installed. ...
> databricks-sdk 0.133.0 requires protobuf<7.0, but you have protobuf 7.36.2
> datasets 3.0.1 requires fsspec[http]<=2024.6.1, but you have fsspec 2026.9.0
> mlflow 3.15.1 requires pandas<3, but you have pandas 3.0.6
> ```
>
> Сервис не импортирует ни один из этих трёх пакетов, на его работу они не
> влияют — но правильный путь всё равно venv из шага 2. Раньше в
> `requirements.txt` лежал дамп `pip freeze` загрязнённого окружения (106
> пакетов, включая `pandas` и `protobuf`), и именно эти лишние пины вызывали
> конфликт. Файл переписан; конфликтов больше нет.

> **Важно про `numpy`.** `chromadb==0.4.24` несовместим с NumPy 2.x: внутри
> используется `np.float_`, удалённый в NumPy 2.0, и `import chromadb` падает
> с `AttributeError`. Пин `numpy==1.26.4` обязателен — иначе сервис не
> поднимется вообще. Та же проблема описана в README проекта `vector-database`.
> На старте сервис проверяет версию ChromaDB и падает с внятным сообщением,
> если она не совпадает с `0.4.24`.

## Быстрый старт (пошагово)

Все команды — из каталога `fastapi-service`, PowerShell. Нужен **один**
терминал для сервиса и **второй** для проверок; в примерах это указано
явно.

### Шаг 1. Открыть терминал в каталоге проекта

```powershell
cd C:\piscine-AI\fastapi-service
```

### Шаг 2. Активировать окружение `piscine2_w4` (из Дня 16)

```powershell
& ..\rag-pipeline\piscine2_w4\Scripts\Activate.ps1
```

В начале строки приглашения должно появиться `(piscine2_w4)`. Проверка:

```powershell
python -c "import fastapi, chromadb, numpy; print(chromadb.__version__, numpy.__version__)"
```

Ожидаемо: `0.4.24 1.26.4`. Если окружения Дня 16 нет — создайте новое и
установите пин-версии из `requirements.txt`:

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`torch==2.14.0` весит ~250 МБ и качается минуту — это нормально.

> **Важно про `numpy`.** `chromadb==0.4.24` несовместим с NumPy 2.x: внутри
> используется `np.float_`, удалённый в NumPy 2.0, и `import chromadb` падает
> с `AttributeError`. Пин `numpy==1.26.4` обязателен — иначе сервис не
> поднимется вообще. Та же проблема описана в README проекта `vector-database`.
> На старте сервис проверяет версию ChromaDB и падает с внятным сообщением,
> если она не совпадает с `0.4.24`.

### Шаг 3. Поднять Ollama (второй, отдельный терминал)

```powershell
ollama serve
```

Демон занимает порт `11434` и работает в фоне — окно можно оставить
открытым и вернуться в основной терминал. Если `ollama serve` скажет
`address already in use`, демон уже запущен: это нормально.

### Шаг 4. Убедиться, что модель скачана

```powershell
ollama list
```

В списке должна быть `llama3.2:3b`. Если её нет:

```powershell
ollama pull llama3.2:3b
```

### Шаг 5. Проверить, что порт 8000 свободен

```powershell
netstat -ano | findstr :8000
```

**Пустой вывод — можно запускать.** Если вывод непустой, порт занят
(типичная причина: предыдущий запуск `uvicorn` не закрыли, или вчерашнее
окно консоли ещё висит):

```powershell
# подставить PID из вывода netstat
taskkill /PID <PID> /F
```

Либо запустить сервис на другом порту — тогда в проверках ниже `8000`
надо заменить на свой порт:

```powershell
uvicorn app.main:app --port 8001
```

### Шаг 6. Запустить сервис (первый терминал)

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Подождать строку `Application startup complete.` Первый старт занимает
~7 с (загрузка весов эмбеддингов), последующие — ~1 с. Сервис остаётся
на переднем плане: `CTRL+C` останавливает его корректно, и только
после этого каталог `chroma_rag/` можно свободно удалять.

`--workers 1` — осознанно. Несколько воркеров делят состояние только через
файловую систему, а каждый поднимает **свой** ретривер со своей копией
весов эмбеддинга: на одной машине это вчетверо памяти ради нулевой выгоды.
Для аудита на одном хосте одного воркера достаточно; на Дне 20, когда
появятся настоящие реплики, состояние переедет во внешнее хранилище, и
тогда воркеров можно будет добавлять.

### Шаг 7. Проверить, что сервис отвечает (второй терминал)

```powershell
curl -s http://localhost:8000/health
```

Ожидаемо `{"status":"ok"}`. Подробный разбор результата — в разделе
«Ожидаемый результат и что он значит».

## Как это работает

### Что происходит между стартом и первым ответом

```text
uvicorn app.main:app
        │
        ▼
   lifespan()                          ← app/main.py:266, один раз на процесс
        │
        ├─ require_chroma_version()    ← версия chromadb должна быть ровно 0.4.24
        ├─ build_retriever()           ← модель эмбеддингов + открытие chroma_rag/
        │     └─ replace_all(KB)       ← только если состав базы отличается от KB
        └─ state["generator"] = None   ← генератор НЕ создаётся здесь, см. ниже
        │
        ▼
   Application startup complete        ← теперь /health отвечает

   ── спустя любое время ──

   POST /query                          ← app/main.py:339
        │
        ├─ pydantic валидирует тело    ← невалидный запрос отсекается ДО входа
        │                                 в хендлер: LLM не тратится, код 422
        ├─ get_generator()              ← ленивое создание LLMClient (app/main.py:215)
        ├─ rag_answer_with_guard()     ← app/rag.py:165
        │     ├─ retriever.retrieve()  ← эмбеддинг вопроса + поиск k ближайших
        │     ├─ top_sim < 0.30 ?      ← порог IDK: сразу «I don't know», БЕЗ вызова LLM
        │     ├─ build_rag_prompt()    ← контекст «Source kb_06: ...» + вопрос
        │     └─ generator.chat()      ← Ollama /api/chat
        └─ QueryResponse(**result)     ← словарь раскладывается по схеме → JSON
```

Два ключевых момента, из которых следует всё остальное поведение:

| Момент | Почему так |
|---|---|
| Ретривер создаётся на старте, генератор — на первом `/query` | Конструктор `LLMClient` бросает `RuntimeError`, если Ollama не запущена. Создай мы генератор в `lifespan`, сервис не поднялся бы вообще и `/health` не отвечал бы. Подробно — решение №1 |
| Хендлеры — обычные `def`, а не `async def` | Ретривер и Ollama блокирующие. Синхронный хендлер FastAPI выполняет в пуле потоков, `async def` — прямо в event loop и заблокировал бы даже `/health` на секунды латентности LLM |

### Куда уходит время одного запроса

```text
запрос
  ├── 20–60 мс   эмбеддинг вопроса + поиск по chroma_rag (HNSW)
  ├── 0 мс       проверка порога IDK  ← вопрос не из базы: выход сразу
  └── 2–4 с       Ollama llama3.2:3b на CPU (первый раз 6–16 с на прогрев)
```

Латентность — это время локальной модели на CPU, а не накладные расходы
HTTP-обёртки. Модель обслуживает запросы последовательно: при `--workers 4`
четыре запроса встанут в очередь к одной модели, и хвост латентности
вырастет вчетверо.

### Что означает `guarded`

| `guarded` | Что произошло | Вызвана ли модель |
|---|---|---|
| `false` | Порог не сработал, ответила модель (возможно, сказала «I don't know» сама) | да |
| `true` | Порог IDK не дал — сервис вернул отказ сам | нет |

Поле есть в ответе в обоих случаях намеренно: по нему видно, отказалась ли
модель сама или её не спрашивали. Для аудита это разные события.

### Переменные окружения

| Переменная | По умолчанию | Зачем |
|---|---|---|
| `RAG_CHROMA_PATH` | `<корень проекта>/chroma_rag` | Путь к базе. На Дне 19 пригодится, чтобы указать путь внутри контейнера, без правки кода |
| `RAG_REINDEX` | не задана | `1` / `true` / `yes` — принудительно пересчитать эмбеддинги, даже если состав базы не изменился. Нужна, если изменились **тексты** документов при том же составе |

### Частые проблемы

| Симптом | Причина | Что делать |
|---|---|---|
| `[Errno 10048] ... only one usage of each socket address` | Порт 8000 уже занят | `netstat -ano \| findstr :8000`, затем `taskkill /PID <PID> /F`, либо `--port 8001` (шаг 5) |
| `AttributeError: np.float_` при старте | NumPy 2.x | `pip install numpy==1.26.4` (шаг 2) |
| `UnicodeDecodeError: 'charmap' codec` при `pip install -r requirements.txt` | `pip` читает requirements в системной кодировке (cp1251) и падает на любом не-ASCII символе | Держать `requirements.txt` в чистом ASCII: без `—`, `ё`, `«»`. Проверить: `Get-Content requirements.txt` не должен содержать ничего не-ASCII |
| `pip's dependency resolver does not take into account all the packages` + список конфликтов | Установка ушла в системный Python, где живут `mlflow` / `datasets` / `databricks-sdk` | Для сервиса безобидно: он их не импортирует. Ставить зависимости в venv из шага 2, а не в общий интерпретатор |
| `chromadb version mismatch — code expects 0.4.24, got ...` | Не та версия ChromaDB | `pip install chromadb==0.4.24` |
| `Application startup failed. Exiting.` | Не переиндексировалась база, нет прав на каталог, либо сломан импорт | Смотреть последнюю строку трейсбека — причина названа прямо в ней |
| `503 LLM service unavailable: Cannot reach Ollama ...` | Демон Ollama не запущен или модель не скачана | Шаги 3–4. **Перезапускать сервис не нужно** — как только Ollama поднимется, следующий `/query` ответит `200` |
| `503 ... Model 'llama3.2:3b' not found` | Модель не скачана | `ollama pull llama3.2:3b` |
| `422 string_too_short` | Пустой `question` | Ошибка клиента, не сервиса. Ограничения объявлены в `QueryRequest` |
| Первый ответ через 15 с, следующие через 3 с | Прогрев Ollama и весов | Норма, не баг |

## Структура проекта

```
fastapi-service/
├── app/
│   ├── __init__.py      # помечает каталог как пакет
│   ├── retriever.py     # Retriever из Дня 16 (ChromaDB + embeddings)
│   ├── llm_client.py    # check_ollama + LLMClient из Дня 16
│   ├── rag.py           # build_rag_prompt + rag_answer из Дня 16
│   └── main.py          # FastAPI-приложение — написано сегодня
├── test_service.py      # Ex 6: httpx-тест по сети, сервис должен быть запущен
├── test_errors.py       # ветки 503/500/422 без остановки Ollama
├── requirements.txt
├── .gitignore
└── chroma_rag/          # база ChromaDB (создаётся при первом старте, в .gitignore)
```

Граница между модулями проведена по одному признаку: **кто знает про HTTP**.

| Модуль | Знает про HTTP | Знает про RAG |
|---|---|---|
| `retriever.py` | нет | только поиск |
| `llm_client.py` | нет | только генерация |
| `rag.py` | нет | вся сборка цикла |
| `main.py` | **да** | ничего: две строки вызова |

Благодаря этому `rag.py`, `retriever.py` и `llm_client.py` переиспользуются
на Дне 19 (Docker) и Дне 20 (оркестрация) без единой правки, а `test_errors.py`
может подменить пайплайн целиком и проверить коды ответов без сети.

### Контракт API

**`GET /health`** — проверка живости. Ответ строго один ключ:

```json
{"status":"ok"}
```

**`POST /query`**

Запрос:

| Поле | Тип | Ограничения | По умолчанию |
|---|---|---|---|
| `question` | string | 1…1000 символов | обязательное |
| `k` | integer | 1…20 | `5` |

Ответ:

| Поле | Тип | Смысл |
|---|---|---|
| `question` | string | эхо исходного вопроса |
| `answer` | string | ответ модели с цитатами `[kb_06]` либо отказ |
| `retrieved_ids` | string[] | документы в контексте, по убыванию similarity |
| `top_similarity` | float | косинусное сходство топ-1 документа |
| `guarded` | bool | `true`, если отказ выдал код **до** вызова модели |

Интерактивная схема: <http://localhost:8000/docs> (Swagger UI) и
<http://localhost:8000/redoc>. Обе страницы генерируются из кода, поэтому
описание в этом README и в OpenAPI не могут разойтись.

## Ожидаемый результат и что он значит

### Старт сервиса

```text
INFO:     Started server process [20912]
INFO:     Waiting for application startup.
2026-10-01 10:19:21,194 INFO  rag_service: RAG service starting (Day 18)
2026-10-01 10:19:21,194 INFO  rag_service: chromadb version: 0.4.24
2026-10-01 10:19:21,195 INFO  rag_service: chroma path:      C:\piscine-AI\fastapi-service\chroma_rag
2026-10-01 10:19:21,195 INFO  rag_service: IDK threshold:    0.3
2026-10-01 10:19:21,196 INFO  sentence_transformers.base.model: No device provided, using cpu
Warning: You are sending unauthenticated requests to the HF Hub. ...       #! шум HF
2026-10-01 10:19:22,122 INFO  sentence_transformers.base.model: Loading SentenceTransformer model from ...
Loading weights: 100%|##########| 103/103 [00:00<00:00, 3315.30it/s]  #! прогрев весов
2026-10-01 10:19:26,967 INFO  rag_service: knowledge base:   6 documents ready
2026-10-01 10:19:26,956 ERROR chromadb.telemetry.product.posthog: Failed to send telemetry ...  #! телеметрия
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO  rag_service: creating LLMClient (first /query request)   #! появляется позже, при первом /query
```

- Строки `#!` — шум сторонних библиотек: обращения к HF Hub, прогрев весов
  torch и телеметрия ChromaDB. На результат не влияют. Строка `ERROR
  chromadb.telemetry...` выглядит пугающе, но относится только к отправке
  анонимной статистики: `posthog==7.60.1` несовместим по сигнатуре с
  темплейтом, который шлёт ChromaDB, и на поиск по базе никак не влияет.
- Путь к базе **не зависит от того, откуда запущен uvicorn** — см. решение №2.
- Между `startup complete` и первым `/query` проходит ~1 с: именно в этот
  момент создаётся `LLMClient` и один раз проверяется доступность Ollama.
- Последняя строка появляется только при **первом** `/query`, а не на старте.
  Это и есть ленивое создание генератора — решение №1.
- Первый старт занимает ~7 с (загрузка весов), последующие — ~1 с:
  переиндексация пропускается, если состав базы не изменился. Если состав
  изменился, перед `knowledge base: ... ready` появится строка
  `indexing knowledge base: 6 documents (collection differs from KB)`.

### Аудит-критичный curl

```powershell
curl -s http://localhost:8000/health
```

```json
{"status":"ok"}
```

```powershell
curl -s -X POST http://localhost:8000/query `
  -H "Content-Type: application/json" `
  -d '{"question":"How does ChromaDB store data on disk?"}'
```

```json
{"question":"How does ChromaDB store data on disk?","answer":"ChromaDB stores data on disk using the PersistentClient API. [kb_06]","retrieved_ids":["kb_06","kb_01","kb_05","kb_03","kb_02"],"top_similarity":0.7476635377383789,"guarded":false}
```

**Как читать результат:**

- `top_similarity` = `0.7477` — **в точности** то же значение, что на Дне 16
  для того же вопроса. Это главное доказательство, что перенос в HTTP ничего
  не изменил: те же эмбеддинги, та же база, тот же порог.
- `retrieved_ids` содержит 5 элементов — это `k=5` по умолчанию.
- `answer` заканчивается цитатой `[kb_06]` — единственным документом, который
  действительно про ChromaDB и про `PersistentClient`. Второй документ в
  выдаче (`kb_01`) тоже про ChromaDB, но про эмбеддинги, поэтому модель его
  не процитировала.
- `guarded: false` — порог IDK не сработал, ответ дала модель.
- Латентность: 6–16 с на прогрев, потом 2–4 с. Это время локального LLM на
  CPU, а не накладные расходы HTTP-обёртки.

### Проверка схемы ответа

```powershell
curl -s -X POST http://localhost:8000/query `
  -H "Content-Type: application/json" `
  -d '{"question":"What is TF-IDF?"}' | jq 'keys'
```

```json
["answer","guarded","question","retrieved_ids","top_similarity"]
```

Пять полей, ровно как в `QueryResponse`. `jq` на Windows обычно ставится
через `winget install jqlang.jq`; без него — `ConvertFrom-Json` в PowerShell.

### Ошибка валидации: 422

```powershell
curl -s -X POST http://localhost:8000/query `
  -H "Content-Type: application/json" -d '{"question":""}'
```

```json
{"detail":[{"type":"string_too_short","loc":["body","question"],"msg":"String should have at least 1 character","input":"","ctx":{"min_length":1}}]}
```

Тело ошибки сгенерировано FastAPI из `ValidationError` — писать его вручную
не нужно и не нужно поддерживать: он всегда соответствует схеме.

### Тесты

```powershell
# Терминал 1 — сервис уже должен работать
uvicorn app.main:app --port 8000 --workers 1

# Терминал 2
python test_service.py --summary
```

```text
  OK  /health -> 200 {'status': 'ok'}
  OK  OpenAPI documents ['/health', '/query'] with correct methods
  OK  QueryResponse schema in OpenAPI declares exactly: ['answer', 'guarded', 'question', 'retrieved_ids', 'top_similarity']
  OK  /query -> 200, top_similarity=0.7477, retrieved=['kb_06', 'kb_01', 'kb_05', 'kb_03', 'kb_02']
  OK  citations ['kb_06'] are all in retrieved_ids
  OK  k=1 honoured — retrieved_ids has exactly 1 element
  OK  /query with empty question -> 422 string_too_short
  OK  /query with k=99 -> 422 (k must be 1..20)
  OK  /query with empty body -> 422 (question is required)
  OK  /query out-of-KB question -> 200 guarded=True (top_similarity=0.0697 < 0.30), no LLM call

=== 10 HTTP CHECKS PASSED ===
```

Ветки ошибок проверяются отдельным файлом — **без остановки Ollama**:

```powershell
python test_errors.py
```

```text
  OK  baseline: /health -> 200
  OK  baseline: /query -> 200, top document is kb_03
  OK  Ollama down: /health still -> 200 (lazy generator pays off)
  OK  Ollama down: /query -> 503, detail = 'LLM service unavailable: Cannot reach Ollama at http://localhost:11434: connection refused. ...'
  OK  model missing: /query -> 503 with a distinct, actionable message
  OK  Ollama back: /query -> 200 again, no restart needed
  OK  pipeline bug: /query -> 500 (not 503) with the exception type named
  OK  Ollama down: invalid input still -> 422, not 503
  OK  retriever missing: /query -> 503 'not ready', not wrapped into 500

=== 9 ERROR-PATH CHECKS PASSED ===
```

Запускать `test_errors.py` можно при работающем сервисе — он поднимает
**своё** приложение через `TestClient` и ни с чем не конфликтует.

## Инженерные решения

Методичка предлагает создать `LLMClient()` прямо в `lifespan`. Ниже — пять
решений, где от предложенного отступили, и почему это было правильно.

### 1. Генератор создаётся лениво, а не в `lifespan`

Это единственное решение, при котором изменение обязательно: наивный вариант
**не работает**.

`LLMClient` в конструкторе вызывает `check_ollama()`, и при недоступном
демоне бросает `RuntimeError`. Создай мы генератор в `lifespan`, произойдёт
следующее:

```text
uvicorn app.main:app
ERROR:    Application startup failed. Exiting.
```

Сервис не поднимется вообще. Для демо это выглядит как «Ollama не запущена»,
а для платформенной команды — как падение деплоя. Хуже всего, что причина
неочевидна: стектрейс указывает в lifespan, а не в `llm_client.py`, и
дежурный инженер идёт чинить FastAPI, который сломан не был.

Поэтому в `lifespan` создаётся только ретривер (он от Ollama не зависит),
а генератор — на первом `/query`, под замком, с кэшированием в `state`:

| Сценарий | Результат |
|---|---|
| Ollama упала **до** старта | Сервис поднимается, `/health` → `200`, `/query` → `503` |
| Ollama упала **после** старта | `/query` → `503` (каждый вызов начинается с `check_ollama`) |
| Ollama поднялась обратно | Следующий `/query` → `200`, **перезапуск не нужен** |

Последняя строка — не очевидная, и она работает только потому, что TTL-кэш
`check_ollama` кэширует **исключительно успех** (это решение осталось с Дня 16).
Кэшировалась бы и неудача, сервис ещё полминуты отвечал бы 503 на уже
починенную систему, и в логах это выглядело бы как «всё сломалось, помогите».

Три строки из `test_errors.py` существуют именно ради этой таблицы.

**Побочный эффект, о котором стоит знать.** Генератор запрашивается до вызова
`rag_answer_with_guard()`, поэтому при упавшей Ollama вопрос, который порог
IDK всё равно отбил бы, тоже получает `503`, а не `200` с отказом. Это
намеренно: во время полного отказа LLM метрика успешных ответов не должна
показывать «всё в порядке». Экономия на вызове LLM при отказе не работает,
но в штатном режиме порог отрабатывает ровно как задумано.

### 2. Путь к базе считается от корня проекта, а не от рабочего каталога

Методичка оставляет `"./chroma_rag"` — путь относительно текущего каталога.
Для скрипта, запускаемого из своего каталога, это верно. Для сервиса — ловушка:
под `systemd` рабочий каталог это `/`, в Docker — `/app` или вообще `/tmp`,
в IDE — корень workspace. База молча создалась бы **в другом месте** при
каждом запуске, и каждая копия считала бы себя настоящей.

```python
# app/retriever.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_PATH = os.environ.get("RAG_CHROMA_PATH", str(PROJECT_ROOT / "chroma_rag"))
```

Заодно появился `RAG_CHROMA_PATH` — на Дне 19 это позволит указать путь
внутри контейнера (том) без правки кода.

### 3. Метод Дня 16 `index()` → `replace_all()`, а не наоборот

В задании написано `state["retriever"].index(KB)`. Такого метода в коде
Дня 16 нет: на code-review его переименовали в `replace_all()`, потому что
`index()` читался как «добавить в индекс», а на деле **стирал всё и
записывал заново**. Возвращать имя `index()` — значит вернуть ложь.

Заодно добавлен `has_exactly()`: переиндексация выполняется только если
состав базы отличается от `KB`. Наивный `replace_all(KB)` на каждом старте
работает, но заставляет пересчитывать эмбеддинги всей базы при каждом
рестарте: на шести документах это секунды впустую, на боевой базе из сотен
тысяч — минуты простоя на каждом деплое. Если состав совпал, но **тексты**
изменились, эмбеддинки останутся старыми — форсировать пересчёт можно
переменной `RAG_REINDEX=1`.

### 4. `except Exception` → 500, но сначала `logger.exception`

Методичка ловит `RuntimeError` → 503 и `Exception` → 500. Разделение верное
и обязательное: `503` обещает клиенту «повтори позже», `500` — «здесь наша
ошибка, разбирайтесь». Клиент с ретраями на `500` захлебнётся бесполезными
повторами и в итоге снимет инстанс с балансировки.

Добавлено три вещи:

1. **`raise ... from e`** — цепочка исключений сохраняется в логах.
2. **`logger.exception(...)` перед ответом** — в `detail` попадает
   `type(e).__name__` и текст ошибки, а полный трейсбек уходит в лог.
   Клиенту трейсбек не нужен и небезопасен, дежурному инженеру — нужен.
3. **Отдельная ветка `except HTTPException: raise`** — ранний `503`
   «retriever не инициализирован» иначе попал бы в общий `except Exception`
   и превратился в `500`, потеряв весь смысл явного кода.

### 5. `/health` проверяет только живость, и это осознанно

Ответ строго `{"status": "ok"}` — один ключ. Проверять внутри Ollama нельзя:
кратковременная недоступность LLM выкинула бы **все** инстансы из ротации
разом, и на вопросы, не требующие LLM, отвечать было бы некому.

Проверка готовности в FastAPI называется `/ready` — «можно ли выполнить
запрос на самом деле». Здесь она не нужна: ретривер поднимается на старте,
а без генератора запрос честно получает `503`. Разделение liveness/readiness
имеет смысл, когда часть функций продолжает работать при деградации
зависимости; здесь при отказе LLM не работает ничего.

## Что стоит сделать перед боевым запуском

Проект — учебный, и следующие вещи превращают его в production-сервис.
Порядок — по убыванию важности.

1. **Кэш ответов.** Один и тот же вопрос сейчас спрашивает LLM заново.
   На Дне 19/20 это первое, что упрётся в производительность: ключ —
   `(question, k, hash(KB))`, хранилище — Redis.
2. **Ограничение параллелизма.** Локальный LLM обслуживает запросы
   последовательно. При `--workers 4` четыре запроса встанут в очередь к
   одной модели, и хвост латентности вырастет вчетверо. Нужен `asyncio.Semaphore`
   или отдельный пул воркеров на стороне Ollama.
3. **`/ready` и метрики.** Prometheus-метрики на `http_requests_total` с
   разбивкой по коду ответа, `rag_top_similarity`, `rag_guarded_total` и
   `rag_llm_latency_seconds`. Без них деградация LLM видна только по жалобам.
4. **Таймаут на вызов LLM.** Сейчас `llama3.2:3b` может висеть минутами на
   сложном промпте, а HTTP-клиент перед балансировщиком отвалится по своему
   таймауту. Явный `timeout` внутри сервиса превращает это в аккуратный `503`.
5. **Калибровка `IDK_THRESHOLD` на реальной нагрузке.** `0.30` — середина
   зазора, измеренного на шести документах. Подробный разбор в README
   проекта `rag-pipeline`, раздел «Выбор порога IDK».
6. **Аутентификация.** Сейчас `/query` открыт всем. Плюс лимит запросов
   на пользователя: иначе один клиент с циклом запросов исчерпает локальный LLM.

## Полезные ссылки

- [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/)
- [FastAPI lifespan events](https://fastapi.tiangolo.com/advanced/events/)
- [Pydantic + FastAPI](https://fastapi.tiangolo.com/tutorial/body/)
- [Pydantic field constraints](https://docs.pydantic.dev/latest/concepts/fields/)
- [uvicorn deployment](https://www.uvicorn.org/deployment/)
- [HTTP status codes 503](https://developer.mozilla.org/ru/docs/Web/HTTP/Status/503)
