"""
Сквозная RAG-логика: сборка промпта, полный цикл запроса, порог IDK.

Перенесено с Дня 16 без изменения логики. Модуль ничего не знает про HTTP
и ничего не знает про FastAPI — это и делает его тестируемым: тот же цикл
«поиск → промпт → генерация» работает и из скрипта, и из хендлера.

Единственное, что важно помнить при чтении: функции возвращают ОБЫЧНЫЙ
словарь, а не pydantic-модель. Схему ответа объявляет app/main.py, и она
совпадает с ключами rag_answer() один в один — см. QueryResponse.
"""

from __future__ import annotations

# ===========================================================================
# Конфигурация
# ===========================================================================

# Порог «I don't know»: если similarity самого релевантного документа ниже
# этого значения, поиск считается неудачным и генератор НЕ вызывается вообще.
# Обоснование значения — README проекта rag-pipeline, раздел «Выбор порога IDK».
# Для сервиса порог особенно важен: сэкономленный вызов LLM — это и
# сэкономленные деньги, и меньшая вероятность ответить на чужой вопрос.
IDK_THRESHOLD = 0.30

# Сколько документов отдавать в контекст по умолчанию.
TOP_K = 5


# ===========================================================================
# Шаблон промпта RAG
# ===========================================================================
# Канонический RAG-промпт состоит из трёх частей:
#
#   1) Системная инструкция — роль модели и жёсткое «используй ТОЛЬКО
#      контекст». Именно эта фраза даёт основное снижение галлюцинаций:
#      без неё модель на вопрос не из базы спокойно отвечает из
#      предобученных знаний, и цитаты в ответе оказываются выдуманными.
#   2) Блок контекста — найденные пассажи с их source ID.
#   3) Вопрос пользователя.
#
# Промпт написан по-английски намеренно: инструкции на английском следуют
# точнее, а база знаний тоже английская — смешивать языки в одном контексте
# не стоит.
#
# ФОРМАТ КОНТЕКСТА ПОДОБРАН ЭМПИРИЧЕСКИ на Дне 16. Наивный вариант из
# учебника нумерует пассажи: "[1] (source: kb_01) ...". На практике
# (llama3.2:3b, temperature=0.0, 5 вопросов) модель в этом случае стабильно
# отвечает "According to [1]" — ссылается на НОМЕР пассажа вместо source ID.
# Поэтому номера пассажей в контексте нет вообще: единственная скобка в
# промпте — формат цитаты, и модель просто копирует её из инструкции.


def build_rag_prompt(question: str, retrieved: list[dict]) -> list[dict]:
    """
    Собирает список сообщений chat-API из вопроса и найденных пассажей.

    Параметры:
        question  (str):       вопрос пользователя.
        retrieved (list[dict]): результат Retriever.retrieve(), список
                               словарей {id, text, similarity}.

    Возвращает:
        list[dict]: [{"role": "system", ...}, {"role": "user", ...}],
                    готовый к отправке в LLMClient.chat().
    """
    # Подпись "Source <id>:" делает id копируемым якорем цитаты: ответ
    # «ChromaDB ... [kb_06]» потом можно проверить регуляркой и сверить
    # с реально выданным контекстом. Для HTTP-сервиса это даёт клиенту
    # машиночитаемый признак, что ответ подкреплён источником.
    context_block = "\n\n".join(
        f"Source {hit['id']}: {hit['text']}"
        for hit in retrieved
    )

    system = (
        "You are a knowledge-base assistant. Answer the question using ONLY "
        "the context provided. "
        "If the context does not contain the answer, reply exactly: "
        "I don't know.\n"
        "Every sentence you write must be supported by the context. End your "
        "answer with the source IDs you used, in square brackets, copied "
        "exactly from the context (e.g. [kb_01]). Cite only the sources you "
        "actually used."
    )

    user = (
        f"Context:\n{context_block}\n\n"
        f"Question: {question}"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ===========================================================================
# Сквозной RAG-цикл и порог IDK
# ===========================================================================
# Это ОДНА функция с необязательным порогом, а не две копии. На Дне 16
# rag_answer и rag_answer_with_guard дублировали тройку
# retrieve -> build_prompt -> chat, и любая правка в одной копии молча
# расходилась со второй.


def rag_answer(
    retriever,
    generator,
    question: str,
    k: int = TOP_K,
    idk_threshold: float | None = None,
) -> dict:
    """
    Полный цикл RAG-запроса: поиск → сборка промпта → генерация.

    Параметры:
        idk_threshold: если задан, работает как порог «I don't know»:
            при top_similarity < idk_threshold генератор НЕ вызывается и
            возвращается отказ. None (по умолчанию) — отвечать всегда.

    Возвращает:
        {
            "question":       str,   — исходный вопрос
            "answer":         str,   — ответ модели либо текст отказа
            "retrieved_ids":  list,  — id документов, попавших в контекст
            "top_similarity": float, — similarity лучшего документа
            "guarded":        bool,  — True, если отказ дал код, а не модель
        }

    Именно эти пять ключей — контракт с HTTP-слоем: QueryResponse в
    app/main.py объявлен один в один под них.

    Поле "guarded" присутствует в обоих случаях: без него нельзя отличить
    «модель сама призналась» (guarded=False, отказ внутри текста) от «код
    не стал спрашивать модель» (guarded=True). Для аудита это разные события.
    """
    retrieved = retriever.retrieve(question, k=k)
    top_sim = retrieved[0]["similarity"] if retrieved else 0.0

    # ВАЖНО ДЛЯ СЕРВИСА: этот early return — единственное место, где запрос
    # проходит БЕЗ обращения к LLM. Из-за него защищённый вопрос не стоит
    # клиенту ни секунды латентности и ни одного вызова модели. Именно
    # поэтому проверка стоит до сборки промпта, а не после.
    if idk_threshold is not None and top_sim < idk_threshold:
        return {
            "question": question,
            "answer": "I don't know. No relevant information found in the knowledge base.",
            "retrieved_ids": [hit["id"] for hit in retrieved],
            "top_similarity": top_sim,
            "guarded": True,
        }

    messages = build_rag_prompt(question, retrieved)
    answer = generator.chat(messages)
    return {
        "question": question,
        "answer": answer.strip(),
        "retrieved_ids": [hit["id"] for hit in retrieved],
        "top_similarity": top_sim,
        "guarded": False,
    }


def rag_answer_with_guard(
    retriever,
    generator,
    question: str,
    k: int = TOP_K,
    idk_threshold: float = IDK_THRESHOLD,
) -> dict:
    """
    Тонкая обёртка над rag_answer с включённым порогом IDK.

    Существует ради читаемости вызовов: всей логики не содержит — вся она
    в rag_answer(..., idk_threshold=...).
    """
    return rag_answer(
        retriever, generator, question, k=k, idk_threshold=idk_threshold
    )
