"""
Ретривер: векторный поиск по базе знаний (ChromaDB + sentence-transformers).

Перенесено с Дня 16 (`rag-pipeline/rag_pipeline.py`) без изменения логики.
Ничего не изменилось по сути, кроме двух вещей, важных именно для сервиса:

  1. Путь к базе теперь НЕ зависит от текущего рабочего каталога.
     Скрипт Дня 16 запускали из своего каталога, и `"./chroma_rag"` указывал
     куда нужно. Сервис запускают откуда угодно: systemd, docker, IDE — и
     `"./chroma_rag"` молча создал бы копию базы в корне `/` или в
     `C:\Windows\System32`. Теперь путь считается от корня проекта,
     а переопределяется переменной окружения RAG_CHROMA_PATH.

  2. Конфигурация вынесена в начало модуля, а не растворена по коду —
     сервис конфигурируется в одном месте перед стартом.

Контракт класса минимален и от Дня 16 не менялся:
    replace_all(docs)      — перезаписать коллекцию документами
    retrieve(query, k)     — вернуть k самых релевантных документов

Класс создаётся ОДИН раз на старте приложения (lifespan в app/main.py) и
живёт до остановки сервиса: модель эмбеддингов грузится с весами на диске
и стоит сотни мегабайт в памяти, создавать её на каждый запрос нельзя.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("rag_service")

# ===========================================================================
# Конфигурация
# ===========================================================================

# Корень проекта — на уровень выше пакета app/. Path.resolve() нужен,
# чтобы путь не зависел от того, через symlink ли запустили сервис.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Версия ChromaDB, под которую написан код. Совпадение проверяет
# app/main.py при старте, а не этот модуль: импорт должен оставаться дешёвым.
CHROMA_VERSION = "0.4.24"

# Модель эмбеддингов. all-MiniLM-L6-v2 даёт 384-мерные векторы.
EMBED_MODEL = "all-MiniLM-L6-v2"

# Имя коллекции внутри базы. chromadb 0.4.24 требует 3–63 символа,
# буквы/цифры/дефис/подчёркивание (проверка check_index_name) — учебниковое
# имя `kb` из двух символов будет отвергнуто с ValueError.
COLLECTION_NAME = "kb_day18"

# Каталог с персистентной базой. По умолчанию — рядом с кодом, рядом с
# README, независимо от того, откуда запущен uvicorn. RAG_CHROMA_PATH
# позволяет на Дне 19 указать путь внутри контейнера (том), не правя код.
CHROMA_PATH = os.environ.get("RAG_CHROMA_PATH", str(PROJECT_ROOT / "chroma_rag"))

# Сколько документов отдавать в контекст по умолчанию.
TOP_K = 5


def embedding_dim(model: SentenceTransformer) -> int:
    """
    Возвращает размерность эмбеддинга модели.

    Имя метода менялось между версиями sentence-transformers: в 2.7.0 (Неделя 2)
    это get_sentence_embedding_dimension(), в 6.x — get_embedding_dimension(),
    причём старое имя ещё работает, но печатает FutureWarning в логи сервиса.
    Берём новое, если есть, иначе старое.
    """
    getter = getattr(model, "get_embedding_dimension", None)
    if getter is None:
        getter = model.get_sentence_embedding_dimension
    return getter()


class Retriever:
    """
    Ретривер на базе ChromaDB + sentence-transformers.

    Владеет тремя ресурсами: путём на диске, embedding-моделью и клиентом
    ChromaDB. Методов ровно два — наполнение базы и поиск по ней.

    Экземпляр НЕ потокобезопасен на запись: ChromaDB-клиент внутри хранит
    кэш состояния коллекции. Поэтому сервис создаёт ретривер один раз на
    старте и только читает из него (см. lifespan в app/main.py).

    СБРОС БАЗЫ. Метода reset() здесь намеренно нет. Наивная реализация
    (присвоить None полям и вызвать shutil.rmtree) не работает на Windows:
    hnswlib держит открытым data_level0.bin, поэтому rmtree падает с
    PermissionError [WinError 32], а объект после исключения остаётся
    с.collection = None и падает на следующем же вызове. Чтобы пересоздать
    базу с нуля — удалите каталог chroma_rag, пока процесс не держит
    клиент открытым.
    """

    def __init__(
        self,
        path: str = CHROMA_PATH,
        model_name: str = EMBED_MODEL,
        collection_name: str = COLLECTION_NAME,
    ):
        self.path = path
        self.collection_name = collection_name
        # Модель грузится в конструкторе — это самая тяжёлая операция проекта.
        # Именно поэтому объект создаётся на старте, а не внутри хендлера.
        self.model = SentenceTransformer(model_name)
        self._open()

    def _open(self) -> None:
        """Открывает клиент ChromaDB на диске и достаёт (или создаёт) коллекцию.

        hnsw:space="cosine" — критично. Без этого Chroma считает расстояние
        в евклидовой метрике, и формула similarity = 1 - distance в retrieve()
        даёт бессмысленные числа, а порог IDK превращается в случайную величину.
        """
        self.client = chromadb.PersistentClient(path=self.path)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "description": "Day 18 knowledge base for the RAG service",
            },
        )

    def replace_all(self, docs: list[tuple[str, str]]) -> None:
        """
        ПЕРЕЗАПИСЫВАЕТ коллекцию документами из docs.

        ВНИМАНИЕ, СЕМАНТИКА НЕОЧЕВИДНА: это не upsert и не дописывание.
        Всё, что было в коллекции, удаляется, и остаются ровно переданные
        документы. Для базы знаний на 6 документов это удобно (повторный
        прогон не оставляет «призраков»), но вызов replace_all() с одним
        документом СОТРЁТ остальные пять. На Дне 16 метод назывался index()
        и это свойство не читалось — имя исправлено, поведение то же.

        Параметры:
            docs: список пар (id, текст). id обязаны быть уникальны.
        """
        if not docs:
            raise ValueError("docs is empty — nothing to index")

        ids = [d[0] for d in docs]
        texts = [d[1] for d in docs]

        # ChromaDB сам кидает DuplicateIDError на повтор, но сообщение
        # не говорит, ЧТО именно сломало скрипт. Проверяем заранее.
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ValueError(f"duplicate source ids: {sorted(duplicates)}")

        # normalize_embeddings=True даёт векторы единичной длины, поэтому
        # скалярное произведение == косинусное сходство.
        embeddings = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

        existing = self.collection.get()["ids"]
        if existing:
            self.collection.delete(ids=existing)

        self.collection.add(documents=texts, embeddings=embeddings, ids=ids)

    def close(self) -> None:
        """
        Освобождает ресурсы ChromaDB-клиента. Вызывается на остановке сервиса.

        Публичного close() у PersistentClient в chromadb 0.4.24 нет, поэтому
        обращаемся к приватному _system.stop(). Закрывать должен тот же класс,
        который клиент создал: иначе знание о внутренностях библиотеки
        расползлось бы по сервисному слою.

        ЗАЧЕМ ЭТО НУЖНО, А НЕ ПОЛЮБОМУ. hnswlib держит открытым
        data_level0.bin, поэтому процесс, не закрывший клиент, на Windows
        не завершается штатно, а каталог базы после остановки сервиса
        нельзя удалить — PermissionError [WinError 32]. На Дне 16 это
        проявлялось как «скрипт завис на выходе».

        Метод не бросает исключений: сбой при освобождении не должен
        превращать аккуратную остановку сервиса в аварийную.
        """
        try:
            self.client._system.stop()  # noqa: SLF001 — публичного close() нет
        except Exception:  # noqa: BLE001 — остановка должна быть безвредной
            logger.debug("chroma client stop() failed", exc_info=True)

    def has_exactly(self, ids: list[str]) -> bool:
        """
        Проверяет, что в коллекции лежат ровно документы с такими id.

        Нужна сервису, чтобы не пересчитывать эмбеддинги всей базы при каждом
        перезапуске: если состав базы не изменился, переиндексация не нужна.
        Сравнение идёт по отсортированным спискам, потому что Chroma не
        гарантирует порядок выдачи.
        """
        return sorted(self.collection.get()["ids"]) == sorted(ids)

    def retrieve(self, query: str, k: int = TOP_K) -> list[dict]:
        """
        Возвращает до k самых релевантных документов по вопросу query.

        Каждый элемент — словарь {id, text, similarity}, где similarity уже
        переведена из расстояния в привычную шкалу «больше = лучше».
        ВАЖНО: при косинусной метрике шкала равна [-1, 1], а не [0, 1] —
        для непохожих текстов similarity бывает отрицательной. Это нормально,
        но сравнивать такое значение с порогом «как с процентом» нельзя.

        ChromaDB не любит n_results больше размера коллекции (сыплет
        предупреждения и капает результаты), поэтому k заранее ограничиваем;
        k <= 0 поднимаем до 1, иначе n_results=0 упадёт внутри ChromaDB.
        """
        size = self.collection.count()
        if size == 0:
            return []

        n_results = max(1, min(k, size))
        q_emb = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        ).tolist()
        result = self.collection.query(query_embeddings=q_emb, n_results=n_results)

        # Структура ответа: каждый ключ — список длины n_queries (=1).
        # documents бывает None, если коллекцию наполняли без текстов
        # (только эмбеддинги) — тогда отдаём пустую строку вместо None,
        # чтобы вызывающий код не падал на склейке.
        documents = result.get("documents") or [[]]
        return [
            {
                "id": result["ids"][0][i],
                "text": documents[0][i] or "",
                # При hnsw:space=cosine расстояние = 1 - косинусное сходство.
                "similarity": 1.0 - result["distances"][0][i],
            }
            for i in range(len(result["ids"][0]))
        ]
