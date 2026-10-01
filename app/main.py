"""
Day 18 — RAG-пайплайн Дня 16, завёрнутый в HTTP-сервис.

Два эндпоинта, и ничего лишнего:

    GET  /health   — проверка живости для балансировщика
    POST /query    — RAG-запрос

ЗАПУСК:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1

ГЛАВНОЕ ПРО ЭТОТ ФАЙЛ — РАЗДЕЛЕНИЕ ОТВЕТСТВЕННОСТИ. Модуль занимается
только HTTP: принимает запрос, зовёт rag_answer_with_guard(), отдаёт
словарь как JSON и переводит исключения в коды ответа. Вся логика RAG
живёт в app/rag.py, векторный поиск — в app/retriever.py, работа с
моделью — в app/llm_client.py. Благодаря этому пайплайн Дня 16
переиспользуется без изменений, а сервисный слой остаётся тонким.

ТРИ РЕШЕНИЯ, КОТОРЫЕ СТОЯТ ДОЛГО ОБЪЯСНЯТЬ (подробности в README):

  1. Ретривер создаётся на старте, генератор — лениво. Причина в том, что
     LLMClient в конструкторе проверяет доступность Ollama и бросает
     RuntimeError, если демон не запущен. Создай мы его в lifespan, сервис
     не смог бы подняться без Ollama — и /health тоже не отвечал бы, то
     есть балансировщик вывел бы из ротации живой, но бесполезный инстанс.
  2. Хендлеры — обычные `def`, а не `async def`. Ретривер и Ollama
     блокирующие; FastAPI выполняет синхронные хендлеры в пуле потоков,
     поэтому event loop не встаёт на колени.
  3. Ошибки разведены по кодам: RuntimeError (Ollama недоступна, модель
     не скачана) — это 503, «приходи позже»; всё остальное — 500. Именно
     поэтому llm_client.py превращает любую свою ошибку в RuntimeError.
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager

import chromadb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.llm_client import LLMClient
from app.rag import IDK_THRESHOLD, TOP_K, rag_answer_with_guard
from app.retriever import CHROMA_PATH, CHROMA_VERSION, Retriever

# Логи настраиваются здесь, а не в библиотечном модуле: app/main.py —
# точка входа приложения, и только ей положено решать, куда писать.
# Uvicorn настраивает только свои логгеры (uvicorn, uvicorn.error,
# uvicorn.access), поэтому без этой строки сообщения приложения ушли бы
# в никуда: у корневого логгера нет ни одного обработчика.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
logger = logging.getLogger("rag_service")


# ===========================================================================
# База знаний
# ===========================================================================
# Та же база, что на Дне 16, — 6 документов о том, чему учились в неделях
# 2–3. Ответы сервиса обязаны приходить отсюда, поэтому в базе знаний
# лежит ровно то, о чём сервис вообще может говорить.

KB: list[tuple[str, str]] = [
    (
        "kb_01",
        "ChromaDB stores embeddings persistently using PersistentClient and "
        "supports nearest-neighbor queries.",
    ),
    (
        "kb_02",
        "Sentence transformers like all-MiniLM-L6-v2 produce 384-dimensional "
        "dense vectors.",
    ),
    (
        "kb_03",
        "TF-IDF is a sparse representation that downweights common words in a corpus.",
    ),
    (
        "kb_04",
        "Cosine similarity ranges from -1 to 1; values close to 1 indicate strong "
        "semantic agreement.",
    ),
    (
        "kb_05",
        "Recall@k measures the fraction of queries whose correct answer falls "
        "within the top-k retrieved results.",
    ),
    (
        "kb_06",
        "ChromaDB version 0.4.24 uses the PersistentClient API for on-disk storage.",
    ),
]

KB_IDS = [doc_id for doc_id, _ in KB]


# ===========================================================================
# Схемы запроса и ответа
# ===========================================================================


class QueryRequest(BaseModel):
    """
    Тело POST /query.

    Ограничения объявлены здесь, а не проверяются вручную, потому что
    FastAPI сам валидирует тело по этой модели ДО входа в хендлер. Следствия
    важны для сервиса:

      — невалидный запрос не доходит до RAG и не тратит вызов LLM;
      — ответ 422 с телом `detail` генерируется фреймворком одинаково
        для всех схем проекта, клиенту не нужно знать наш код.
    """

    # min_length=1 отсекает пустую строку (её неоднозначно понимают
    # разные клиенты), max_length=1000 ограничивает размер промпта.
    question: str = Field(..., min_length=1, max_length=1000)
    # k — размер выдачи ретривера. Потолок 20 совпадает с реалистичной
    # длиной контекста: больше документов в промпте модель начинает
    # цитировать менее релевантные, а латентность растёт линейно.
    k: int = Field(TOP_K, ge=1, le=20)


class QueryResponse(BaseModel):
    """
    Тело успешного ответа POST /query.

    Объявлено один в один под ключи, которые возвращает rag_answer(), и
    поэтому заполняется через QueryResponse(**result). Ключи:

      question        — вопрос, как его прислал клиент (эхо для логов);
      answer          — ответ модели с цитатами вида [kb_06] либо отказ;
      retrieved_ids   — документы, попавшие в контекст, по убыванию
                       similarity; клиент может проверить цитаты ответа
                       против этого списка;
      top_similarity  — косинусное сходство топ-1 документа, то есть
                       величина, по которой сработал порог IDK;
      guarded         — True, если отказ выдал код ДО вызова модели.
                       Поле есть в обоих случаях намеренно: по нему видно,
                       отказалась ли модель сама или её не спрашивали.
    """

    question: str
    answer: str
    retrieved_ids: list[str]
    top_similarity: float
    guarded: bool


# ===========================================================================
# Состояние приложения
# ===========================================================================
# Ключи создаются в lifespan и живут до остановки сервиса. Отдельный
# объект состояния (вместо «просто» глобальных переменных) нужен, чтобы
# при переходе на FastAPI-приложения с несколькими процессами состояние
# можно было перенести в app.state без переписывания хендлеров.

state: dict = {}

# Создание генератора идёт под замком. Ретривер и Ollama блокирующие, а
# синхронные хендлеры FastAPI выполняются в пуле из нескольких потоков:
# без замка два одновременных запроса к холодному сервису создали бы
# два LLMClient, и один из них остался бы впустую висеть в памяти.
_generator_lock = threading.Lock()


def require_chroma_version(expected: str = CHROMA_VERSION) -> str:
    """
    Проверяет, что установлена ровно та версия ChromaDB, под которую написан код.

    Бросает RuntimeError, а не использует assert: под python -O assert
    вырезается, и сервис молча продолжил бы работу на несовместимом API и
    словил невнятный AttributeError в глубине библиотеки — уже на первом
    же запросе пользователя, а не на старте.
    """
    actual = chromadb.__version__
    if actual != expected:
        raise RuntimeError(
            f"chromadb version mismatch — code expects {expected}, got {actual}. "
            f"Install the pinned version: pip install chromadb=={expected}"
        )
    return actual


def build_retriever() -> Retriever:
    """
    Создаёт ретривер и приводит базу в соответствие с KB.

    Переиндексация происходит только если состав базы отличается от KB.
    Наивный `replace_all(KB)` на каждом старте работал бы, но заставлял
    пересчитывать эмбеддинги всех документов при каждом рестарте сервиса:
    на шести документах это секунды на пустом месте, а на боевой базе из
    сотен тысяч — минуты простоя при каждом деплое.

    Если состав базы совпал, но тексты документов изменились, эмбеддинги
    останутся от старых. Форсировать пересчёт — переменная окружения
    RAG_REINDEX=1 (проверяется строкой ниже).
    """
    retriever = Retriever(path=CHROMA_PATH)

    forced = os.environ.get("RAG_REINDEX", "").lower() in {"1", "true", "yes"}
    if forced or not retriever.has_exactly(KB_IDS):
        reason = "RAG_REINDEX is set" if forced else "collection differs from KB"
        logger.info("indexing knowledge base: %d documents (%s)", len(KB), reason)
        retriever.replace_all(KB)

    return retriever


def get_generator() -> LLMClient:
    """
    Возвращает LLMClient, создавая его при первом обращении.

    Ленивое создание — ключевое решение дня. Проверка поведения:

      — Ollama упала ДО старта сервиса.
        Наивный вариант (LLMClient() в lifespan) не дал бы подняться
        uvicorn: конструктор бросает RuntimeError, lifespan падает,
        процесс выходит. Балансировщик не получает /health и выводит
        инстанс из ротации — а чинить его можно только вручную.
        Здесь же сервис поднимается, /health отвечает `ok`, а /query
        возвращает 503 с понятным текстом: LLM недоступна, повторите.

      — Ollama упала ПОСЛЕ старта.
        LLMClient уже лежит в state и переиспользоваться не будет, но
        каждый его вызов начинается с check_ollama(), поэтому 503
        появится автоматически. TTL-кэш кэширует ТОЛЬКО успех, так что
        после рестарта демона сервис оживает сам, без перезапуска.

    ОДНА ОГОВОРКА, о которой стоит знать. Генератор запрашивается ДО вызова
    rag_answer_with_guard(), поэтому при упавшей Ollama вопрос, который порог
    IDK всё равно отбил бы, тоже получает 503, а не 200 «I don't know».
    Это намеренно: во время полного отказа LLM метрика успешных ответов не
    должна показывать «всё в порядке», иначе деградация останется незамеченной.
    Обратная сторона — экономия на вызове LLM при отказе не работает, но в
    штатном режиме порог отрабатывает ровно так, как задумано на Дне 16.
    """
    generator = state.get("generator")
    if generator is not None:
        return generator

    # Двойная проверка под замком (double-checked locking): вне замка она
    # нужна, чтобы не блокировать все запросы на чтение одного словаря,
    # внутри — чтобы не создать второй клиент, если два потока прошли
    # первую проверку одновременно.
    with _generator_lock:
        generator = state.get("generator")
        if generator is None:
            logger.info("creating LLMClient (first /query request)")
            generator = LLMClient()
            state["generator"] = generator
    return generator


# ===========================================================================
# Приложение
# ===========================================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan-обработчик: поднимает тяжёлое на старте, освобождает на выходе.

    Выполняется один раз на процесс — и это ровно то, что нужно ретриверу с
    его весами на сотни мегабайт. Параметр `app` — это тот же объект, что
    передан в FastAPI(...); имя параметра перекрывает глобальную переменную
    app внутри функции, и это стандартная сигнатура из документации.

    Порядок шагов неслучаен: сначала проверка версии (дешёвая, падает с
    внятным сообщением), потом ретривер (тяжёлый), и только потом сервис
    объявляет себя готовым принимать соединения. Если что-то из этого
    упало, uvicorn не стартует вовсе — и это осознанно: без индекса ни один
    запрос не может быть выполнен, поэтому «живой, но бесполезный» инстанс
    в ротации хуже, чем явная ошибка развёртывания.
    """
    logger.info("RAG service starting (Day 18)")
    logger.info("chromadb version: %s", require_chroma_version())
    logger.info("chroma path:      %s", CHROMA_PATH)
    logger.info("IDK threshold:    %s", IDK_THRESHOLD)

    # Единственный тяжёлый объект создаётся здесь, а не в хендлере.
    state["retriever"] = build_retriever()
    logger.info(
        "knowledge base:   %d documents ready", state["retriever"].collection.count()
    )

    # Генератор намеренно НЕ создаётся здесь — см. get_generator().
    state["generator"] = None

    yield  # --- здесь сервис обслуживает запросы ---

    # На выходе явно закрываем клиент ChromaDB — иначе hnswlib держит
    # открытым data_level0.bin, процесс на Windows не завершается штатно,
    # а каталог базы сразу после остановки нельзя удалить.
    retriever = state.pop("retriever", None)
    if retriever is not None:
        retriever.close()
    state.clear()
    logger.info("RAG service stopped")


app = FastAPI(
    title="RAG Service",
    version="0.1.0",
    description=(
        "HTTP-обёртка над RAG-пайплайном Дня 16 (ChromaDB + sentence-transformers "
        "+ Ollama). Отвечает только по встроенной базе знаний и в каждом "
        "ответе ставит ссылку на источник."
    ),
    lifespan=lifespan,
)


@app.get("/health", tags=["service"])
def health() -> dict:
    """
    Проверка живости для балансировщика: сервис жив и принимает соединения.

    Ответ СПЕЦИАЛЬНО ровно такой — один ключ, одно слово. Это условие
    liveness, а не готовности: балансировщику нужно знать, что процесс не
    упал, и ничего больше. Проверять Ollama здесь нельзя — иначе кратковременная
    недоступность LLM выкинула бы все инстансы из ротации разом, и на
    вопросы, не требующие LLM, отвечать было бы некому.

    Проверка готовности (можно ли выполнить запрос на самом деле) в FastAPI
    называется /ready. В этом сервисе она не нужна: ретривер поднимается на
    старте, а без генератора запрос честно получает 503.
    """
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse, tags=["rag"])
def query(req: QueryRequest) -> QueryResponse:
    """
    RAG-запрос: вопрос на входе, ответ с цитатами и источниками на выходе.

    Хендлер синхронный (`def`, не `async def`) — сознательно. Ретривер и
    Ollama блокирующие: если объявить хендлер `async def`, он выполнялся бы
    прямо в event loop и заблокировал бы его на все секунды латентности LLM —
    включая /health, то есть сервис выглядел бы зависшим для всей платформы.
    FastAPI выполняет синхронные хендлеры в пуле потоков, и блокировка
    затрагивает только один поток.

    Здесь ровно две строки бизнес-логики (вызов rag_answer_with_guard и
    упаковка ответа). Всё остальное — перевод исключений в коды ответа.
    """
    # Страховка на случай, если кто-то вызовет хендлер в обход lifespan
    # (например, в тесте через прямой импорт). В норме сюда не попасть.
    retriever = state.get("retriever")
    if retriever is None:
        raise HTTPException(
            status_code=503, detail="Service is not ready: retriever is not initialised"
        )

    try:
        # Единственная точка, где сервис знает про генератор. Если Ollama
        # недоступна, LLMClient() бросит RuntimeError — его ловим ниже.
        generator = get_generator()

        # Словарь из rag_answer() раскладывается в QueryResponse по именам
        # ключей: question, answer, retrieved_ids, top_similarity, guarded.
        result = rag_answer_with_guard(
            retriever,
            generator,
            question=req.question,
            k=req.k,
        )
    except RuntimeError as e:
        # 503 Service Unavailable: демон Ollama недоступен, нужная модель не
        # скачана или генератор не успел ответить. Клиент может повторить
        # запрос позже — поэтому честный код 503, а не 500.
        # Текст ошибки в detail оставлен намеренно: он уже понятный,
        # написан в llm_client.py специально для того, чтобы дойти до
        # человека, читающего ответ сервиса.
        logger.warning("LLM unavailable for question %r: %s", req.question, e)
        raise HTTPException(
            status_code=503, detail=f"LLM service unavailable: {e}"
        ) from e
    except HTTPException:
        # Наш же HTTPException (например, 503 выше по стеку) пробрасываем
        # как есть, не заворачивая в 500.
        raise
    except Exception as e:
        # Всё остальное — 500. Сначала логируем traceback целиком:
        # клиенту достаточно type(e).__name__ и текста, а разбираться
        # придётся по логам сервиса.
        logger.exception("unexpected error while answering %r", req.question)
        raise HTTPException(
            status_code=500, detail=f"unexpected error: {type(e).__name__}: {e}"
        ) from e

    return QueryResponse(**result)
