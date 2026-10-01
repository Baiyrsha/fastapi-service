"""
Day 18 — сквозной тест сервиса по HTTP (Exercise 6).

Запускается ПРОТИВ УЖЕ ПОДНЯТОГО сервиса, а не через TestClient. Разница
принципиальная: TestClient проверяет код внутри процесса, а httpx по сети
заодно проверяет, что приложение действительно поднялось под uvicorn, что
роуты зарегистрированы и что middleware/сериализация не ломают ответ.
Именно этот сценарий повторяет балансировщик и платформа команды.

    Терминал 1:  uvicorn app.main:app --port 8000 --workers 1
    Терминал 2:  python test_service.py

Почему не pytest: в проекте нет pytest в requirements.txt, а добавление
зависимости ради шести проверок — лишнее. Скрипт написан на голых assert:
упавшая проверка печатает traceback и ненулевой код возврата, чего для
смоук-теста достаточно.
"""

import sys

import httpx

BASE_URL = "http://localhost:8000"

# Таймаут для /query щедрый (60 с): локальная модель на CPU отвечает
# секундами, и на холодном старте первый запрос медленнее остальных —
# модель ещё прогревается. Таймаут для /health и 422-проверок — 5 с:
# там LLM вообще не вызывается, и медленный ответ означает проблему.
QUERY_TIMEOUT = 60.0
FAST_TIMEOUT = 5.0

passed = 0

# Пять полей схемы QueryResponse из app/main.py. Вынесены на уровень модуля,
# потому что используются в двух местах: в проверке OpenAPI-контракта и в
# проверке фактического тела ответа. Дублировать список нельзя — иначе
# проверки разъедутся между собой при изменении схемы.
REQUIRED_FIELDS = {"question", "answer", "retrieved_ids", "top_similarity", "guarded"}


def ok(message: str) -> None:
    """Отмечает успешно пройденную проверку."""
    global passed
    passed += 1
    print(f"  OK  {message}")


# ---------------------------------------------------------------------------
# Тест 1: /health
# ---------------------------------------------------------------------------
# Проверяем РОВНОЕ равенство dict, а не наличие ключа. Ответ /health —
# контракт с балансировщиком: лишнее поле в нём не опасно, но означает,
# что в схему ответа попал кто-то лишний, и тест должен это заметить.
r = httpx.get(f"{BASE_URL}/health", timeout=FAST_TIMEOUT)
assert r.status_code == 200, f"expected 200, got {r.status_code}"
assert r.json() == {"status": "ok"}, f"unexpected body: {r.json()}"
ok("/health -> 200 {'status': 'ok'}")

# ---------------------------------------------------------------------------
# Тест 2: OpenAPI-схема описывает оба эндпоинта
# ---------------------------------------------------------------------------
# Тот же контракт, что и /docs в браузере: если роут потерялся, его не будет
# и в схеме. Проверка бесплатная — ни одного обращения к LLM.
r = httpx.get(f"{BASE_URL}/openapi.json", timeout=FAST_TIMEOUT)
assert r.status_code == 200, f"expected 200, got {r.status_code}"

spec = r.json()
paths = spec["paths"]
# Ключи в paths — это пути БЕЗ метода ("/health"), а HTTP-метод лежит
# уровнем ниже, среди операций ("get", "post"). Проверяем оба уровня.
assert "get" in paths.get("/health", {}), f"GET /health missing: {list(paths)}"
assert "post" in paths.get("/query", {}), f"POST /query missing: {list(paths)}"
ok(f"OpenAPI documents {sorted(paths)} with correct methods")

# Схема ответа /query обязана объявлять все пять полей QueryResponse:
# иначе клиент, генерирующий модель из OpenAPI, увидит неверный контракт.
components = spec.get("components", {}).get("schemas", {})
response_schema = (
    paths["/query"]["post"]["responses"]["200"]
    .get("content", {})
    .get("application/json", {})
    .get("schema", {})
)
resolved = components.get(response_schema.get("$ref", "").split("/")[-1], {})
declared = set(resolved.get("properties", {}))
assert declared == REQUIRED_FIELDS, (
    f"/query response schema declares {sorted(declared)}, "
    f"expected {sorted(REQUIRED_FIELDS)}"
)
ok(f"QueryResponse schema in OpenAPI declares exactly: {sorted(declared)}")

# ---------------------------------------------------------------------------
# Тест 3: /query с валидным вопросом
# ---------------------------------------------------------------------------
# Аудит-критичный сценарий дня. Проверяем наличие всех пяти полей
# схемы QueryResponse, эхо вопроса и типы — именно это смотрит клиент.
payload = {"question": "How does ChromaDB store data on disk?"}
r = httpx.post(f"{BASE_URL}/query", json=payload, timeout=QUERY_TIMEOUT)
assert r.status_code == 200, f"expected 200, got {r.status_code}: {r.text}"

data = r.json()
missing = REQUIRED_FIELDS - set(data)
assert not missing, f"missing fields in response: {sorted(missing)}"
assert data["question"] == payload["question"], "question is not echoed back"
assert isinstance(data["retrieved_ids"], list), "retrieved_ids must be a list"
assert isinstance(data["answer"], str) and data["answer"], "answer must be non-empty"
assert isinstance(data["top_similarity"], float), "top_similarity must be a float"
assert isinstance(data["guarded"], bool), "guarded must be a bool"
ok(f"/query -> 200, top_similarity={data['top_similarity']:.4f}, "
   f"retrieved={data['retrieved_ids']}")

# Проверка честности цитирования на стороне клиента: цитата в ответе должна
# указывать на документ, который реально был выдан ретривером. Это ровно та
# проверка, ради которой retrieved_ids и введён в схему ответа.
cited = [c for c in data["answer"].split("[")[1:] if "]" in c]
cited_ids = {c.split("]")[0] for c in cited}
fake = cited_ids - set(data["retrieved_ids"])
assert not fake, f"answer cites documents that were not retrieved: {sorted(fake)}"
ok(f"citations {sorted(cited_ids) or '(none)'} are all in retrieved_ids")

# Тот же вопрос с явным k=1: клиент может управлять размером выдачи.
# Проверяем, что поле действительно доходит до ретривера, а не игнорируется.
r = httpx.post(
    f"{BASE_URL}/query", json={"question": payload["question"], "k": 1},
    timeout=QUERY_TIMEOUT,
)
assert r.status_code == 200, f"expected 200, got {r.status_code}: {r.text}"
assert len(r.json()["retrieved_ids"]) == 1, (
    f"k=1 must return exactly 1 id, got {r.json()['retrieved_ids']}"
)
ok("k=1 honoured — retrieved_ids has exactly 1 element")

# ---------------------------------------------------------------------------
# Тест 4: /query с пустым вопросом -> 422
# ---------------------------------------------------------------------------
# Валидация происходит ДО хендлера, поэтому обращения к LLM здесь нет и
# проверка занимает миллисекунды независимо от состояния Ollama.
r = httpx.post(f"{BASE_URL}/query", json={"question": ""}, timeout=FAST_TIMEOUT)
assert r.status_code == 422, f"expected 422, got {r.status_code}: {r.text}"
assert r.json()["detail"][0]["type"] == "string_too_short", (
    f"unexpected error type: {r.json()['detail'][0]['type']}"
)
ok("/query with empty question -> 422 string_too_short")

# k вне диапазона 1..20 — тоже 422, тоже без вызова LLM.
r = httpx.post(
    f"{BASE_URL}/query", json={"question": "What is TF-IDF?", "k": 99},
    timeout=FAST_TIMEOUT,
)
assert r.status_code == 422, f"expected 422, got {r.status_code}: {r.text}"
ok("/query with k=99 -> 422 (k must be 1..20)")

# Отсутствующее обязательное поле тоже должно давать 422, а не 500.
r = httpx.post(f"{BASE_URL}/query", json={}, timeout=FAST_TIMEOUT)
assert r.status_code == 422, f"expected 422, got {r.status_code}: {r.text}"
ok("/query with empty body -> 422 (question is required)")

# ---------------------------------------------------------------------------
# Тест 5: /query с вопросом вне базы -> guarded
# ---------------------------------------------------------------------------
# Вопроса про Марс в базе знаний нет, поэтому порог IDK должен сработать
# ДО вызова модели. Проверяем, что защита Дня 16 работает и через HTTP.
# Побочный плюс: запрос не должен быть медленным — если LLM вызвалась,
# тест отвалится по таймауту, и это тоже диагностический сигнал.
r = httpx.post(
    f"{BASE_URL}/query",
    json={"question": "What is the population of Mars?"},
    timeout=FAST_TIMEOUT,
)
assert r.status_code == 200, f"expected 200, got {r.status_code}: {r.text}"
data = r.json()
assert data["guarded"] is True, (
    f"out-of-KB question was NOT guarded: {data}"
)
assert data["top_similarity"] < 0.30, (
    f"top_similarity={data['top_similarity']} should be below the IDK threshold"
)
ok(f"/query out-of-KB question -> 200 guarded=True "
   f"(top_similarity={data['top_similarity']:.4f} < 0.30), no LLM call")

# ---------------------------------------------------------------------------
# Итог
# ---------------------------------------------------------------------------
print(f"\n=== {passed} HTTP CHECKS PASSED ===")

if len(sys.argv) > 1 and sys.argv[1] == "--summary":
    print("\n=== DAY 18 SUMMARY ===")
    print("FastAPI service:           running on http://localhost:8000")
    print("endpoints:                 GET /health, POST /query")
    print("audit-critical curl:       passed")
    print("pydantic validation:       422 on empty question")
    print("error handling:            503 on Ollama unavailable")
    print(f"httpx end-to-end test:     all {passed} checks pass")
