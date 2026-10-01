"""
Day 18 — проверки веток ошибок (Exercise 5) БЕЗ работающего Ollama.

Зачем этот файл, если есть test_service.py
-------------------------------------------
Упражнение 5 предлагает проверить 503, остановив демон Ollama. Способ рабочий,
но он требует ручного действия и ломает всё, что concurrentlydepends от LLM.
Здесь тот же путь кода проверяется подменой `check_ollama` — Ollama можно не
трогать, тест детерминирован и ничего не ломает.

Главное, что здесь проверяется, — НЕ код ответа, а решение о ленивом создании
генератора. Утверждение, которое обязано быть правдой:

    /health отвечает 200 ДАЖЕ ТОГДА, когда LLM недоступна

Именно ради этого LLMClient создаётся на первом /query, а не в lifespan.
Наивный вариант (LLMClient() в lifespan) не дал бы сервису подняться без
Ollama, и балансировщик не получал бы /health вообще.

Запуск (сервис на порту 8000 НЕ нужен, скрипт поднимает приложение сам):
    python test_errors.py
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

import app.llm_client as llm_client
import app.main as main

# Текст ошибки повторяет настоящий из llm_client.check_ollama: важно
# проверить, что наружу уходит читаемое сообщение, а не «Connection refused».
FAKE_OLLAMA_DOWN = (
    "Cannot reach Ollama at http://localhost:11434: connection refused. "
    "Make sure the Ollama daemon is running."
)
FAKE_MODEL_MISSING = "Model 'llama3.2:3b' not found. Available: ['gemma3:4b']."

passed = 0


def ok(message: str) -> None:
    """Отмечает успешно пройденную проверку."""
    global passed
    passed += 1
    print(f"  OK  {message}")


# ---------------------------------------------------------------------------
# Поднимаем приложение через lifespan — ровно так же, как это делает uvicorn.
# TestClient работает внутри процесса и в отличие от httpx не требует
# поднятого сервера: проверяется ровно тот же код, что и в бою.
# ---------------------------------------------------------------------------
with TestClient(main.app) as client:

    # -----------------------------------------------------------------------
    # 1. Базовая линия: с живым Ollama сервис полностью работоспособен
    # -----------------------------------------------------------------------
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}, r.text
    ok("baseline: /health -> 200")

    r = client.post("/query", json={"question": "What is TF-IDF?"})
    assert r.status_code == 200, f"expected 200, got {r.status_code}: {r.text}"
    assert r.json()["retrieved_ids"][0] == "kb_03", (
        f"expected kb_03 on top, got {r.json()['retrieved_ids']}"
    )
    ok("baseline: /query -> 200, top document is kb_03")

    # -----------------------------------------------------------------------
    # 2. Ollama недоступна -> /query даёт 503
    # -----------------------------------------------------------------------
    # Подменяем check_ollama в модуле llm_client: LLMClient вызывает его
    # через глобальное имя, поэтому подмена действует и на конструктор,
    # и на каждый вызов chat().
    with patch.object(
        llm_client, "check_ollama", side_effect=RuntimeError(FAKE_OLLAMA_DOWN)
    ):
        # /health продолжает отвечать — ради этого и сделано ленивое создание
        # генератора. Если бы LLMClient создавался в lifespan, здесь был бы
        # 503, а сервис вообще не поднялся бы.
        r = client.get("/health")
        assert r.status_code == 200, (
            f"/health must stay 200 while Ollama is down, got {r.status_code}"
        )
        ok("Ollama down: /health still -> 200 (lazy generator pays off)")

        r = client.post("/query", json={"question": "What is TF-IDF?"})
        assert r.status_code == 503, f"expected 503, got {r.status_code}: {r.text}"
        detail = r.json()["detail"]
        assert detail.startswith("LLM service unavailable: "), (
            f"unexpected detail prefix: {detail!r}"
        )
        # Текст ошибки обязан быть понятным человеку, читающему ответ
        # сервиса, — ради этого он и написан в llm_client.py вручную.
        assert "Cannot reach Ollama" in detail, f"detail lost the reason: {detail!r}"
        ok(f"Ollama down: /query -> 503, detail = {detail!r}")

    # -----------------------------------------------------------------------
    # 3. Модель не скачана -> тоже 503 (тот же класс ошибки, другой текст)
    # -----------------------------------------------------------------------
    # Отдельная проверка потому, что это ДРУГАЯ причина: демон жив, поэтому
    # по коду ответа не отличить «Ollama упала» от «модели нет», но по тексту
    # в detail — можно. Клиент, умеющий качать модель, читает это и чинит.
    with patch.object(
        llm_client, "check_ollama", side_effect=RuntimeError(FAKE_MODEL_MISSING)
    ):
        r = client.post("/query", json={"question": "What is TF-IDF?"})
        assert r.status_code == 503, f"expected 503, got {r.status_code}: {r.text}"
        assert "not found" in r.json()["detail"], r.json()["detail"]
        ok("model missing: /query -> 503 with a distinct, actionable message")

    # -----------------------------------------------------------------------
    # 4. Восстановление: LLM снова доступна -> сервис оживает САМ
    # -----------------------------------------------------------------------
    # Важнейшая проверка дня. Кэш check_ollama хранит ТОЛЬКО успех, поэтому
    # после рестарта демона первый же запрос снова доходит до модели.
    # Если бы успешный результат кэшировался надолго, сервис продолжал бы
    # отвечать 503 ещё полминуты после починки — и в логах это выглядело бы
    # как «всё сломалось, помогите», хотя всё уже починили.
    r = client.post("/query", json={"question": "What is TF-IDF?"})
    assert r.status_code == 200, (
        f"service must recover on its own after Ollama returns, got {r.status_code}"
    )
    assert r.json()["guarded"] is False
    ok("Ollama back: /query -> 200 again, no restart needed")

    # -----------------------------------------------------------------------
    # 5. Не-RuntimeError из пайплайна -> 500, а не 503
    # -----------------------------------------------------------------------
    # Разделение кодов: 503 обещает «повторите позже», 500 — «тут наша
    # ошибка, разбирайтесь». Смешать их нельзя: клиент с ретраями на 500
    # захлебнётся бесполезными повторами и в итоге снимет инстанс с балансировки.
    with patch.object(
        main, "rag_answer_with_guard", side_effect=ValueError("boom")
    ):
        r = client.post("/query", json={"question": "What is TF-IDF?"})
        assert r.status_code == 500, f"expected 500, got {r.status_code}: {r.text}"
        assert r.json()["detail"].startswith("unexpected error: ValueError: "), (
            f"unexpected detail: {r.json()['detail']!r}"
        )
        ok("pipeline bug: /query -> 500 (not 503) with the exception type named")

    # -----------------------------------------------------------------------
    # 6. Валидация не зависит от состояния зависимостей
    # -----------------------------------------------------------------------
    # 422 должен возвращаться даже при упавшем Ollama: валидация происходит
    # до хендлера, поэтому ни ретривер, ни генератор в ней не участвуют.
    with patch.object(
        llm_client, "check_ollama", side_effect=RuntimeError(FAKE_OLLAMA_DOWN)
    ):
        r = client.post("/query", json={"question": ""})
        assert r.status_code == 422, f"expected 422, got {r.status_code}: {r.text}"
        ok("Ollama down: invalid input still -> 422, not 503")

    # -----------------------------------------------------------------------
    # 7. HTTPException из хендлера не заворачивается в 500
    # -----------------------------------------------------------------------
    # Ранний возврат 503 («retriever не инициализирован») обязан дойти до
    # клиента как 503. Без отдельной ветки except HTTPException: raise
    # его перехватил бы общий except Exception и превратил в 500 —
    # потерялся бы весь смысл явного кода.
    saved_retriever = main.state.get("retriever")
    main.state.pop("retriever", None)
    try:
        r = client.post("/query", json={"question": "What is TF-IDF?"})
        assert r.status_code == 503, f"expected 503, got {r.status_code}: {r.text}"
        assert "not ready" in r.json()["detail"], r.json()["detail"]
        ok("retriever missing: /query -> 503 'not ready', not wrapped into 500")
    finally:
        main.state["retriever"] = saved_retriever

print(f"\n=== {passed} ERROR-PATH CHECKS PASSED ===")
print("Ollama was never stopped: check_ollama was patched in-process.")
