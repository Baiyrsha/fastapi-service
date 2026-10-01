"""
Генератор: тонкий клиент поверх Ollama (Day 16, День 11).

Перенесено с Дня 16 без изменения логики. Для сервиса важны два свойства,
которые День 16 уже обеспечил, а сегодня они становятся контрактом с HTTP:

  1. ЛЮБАЯ проблема с Ollama превращается в RuntimeError с понятным текстом.
     Это позволяет app/main.py отличить «сервис недоступен» (503, клиент
     повторит запрос позже) от «ошибка в коде» (500). Сырое
     `ConnectionRefusedError` из глубины urllib3 такой возможности не даёт:
     по типу исключения непонятно, чья это вина.

  2. check_ollama() вызывается перед КАЖДЫМ обращением к модели, а не только
     в конструкторе. Для CLI это было аккуратностью, для сервиса — условием
     работоспособности: демон Ollama может упасть уже после старта, и без
     повторной проверки клиент получал бы сырую ошибку соединения вместо
     внятного 503.

Кэш TTL на check_ollama остаётся: под нагрузкой на каждый HTTP-запрос
идти в сеть за проверкой демона — лишняя зависимость от сети на пустом месте.
"""

from __future__ import annotations

import time

import ollama
import requests

# ===========================================================================
# Конфигурация
# ===========================================================================

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"

# TTL-кэш для check_ollama: ключ (host, model) -> время последней успешной
# проверки. 30 секунд — компромисс: демон, упавший секунду назад, будет замечен
# почти сразу, а серия запросов подряд не порождает серию обращений к сети.
_LAST_CHECKED: dict[tuple[str, str], float] = {}
_CHECK_TTL_S = 30.0


def check_ollama(host: str = DEFAULT_HOST, model: str = DEFAULT_MODEL) -> None:
    """
    Проверяет, что демон Ollama запущен и нужная модель скачана.

    Результат кэшируется на 30 секунд: пакетный прогон делает десятки запросов,
    и без кэша каждый из них ходил бы в сеть лишний раз.

    Любая проблема превращается в RuntimeError с понятным текстом —
    вместо сырого «Connection refused» из глубины urllib3. Именно на этот
    RuntimeError app/main.py отвечает 503, поэтому текст ошибки попадает
    прямо в тело ответа и должен быть читаемым.
    """
    key = (host, model)
    if time.monotonic() - _LAST_CHECKED.get(key, 0.0) < _CHECK_TTL_S:
        return  # недавно проверили этот же host + модель — повтор не нужен

    try:
        # Короткий таймаут, чтобы не висеть в ожидании вечно.
        r = requests.get(f"{host}/api/tags", timeout=2.0)
    except requests.exceptions.RequestException as e:
        raise RuntimeError(
            f"Cannot reach Ollama at {host}: {e}. "
            "Make sure the Ollama daemon is running. "
            "(macOS: Applications > Ollama, Linux: `ollama serve`)."
        ) from e

    r.raise_for_status()

    try:
        available = [m["name"] for m in r.json().get("models", [])]
    except ValueError as e:
        # Например, вместо JSON пришёл HTML от прокси — тоже понятная ошибка.
        raise RuntimeError(
            f"Unexpected response from Ollama at {host} (expected JSON): {e}"
        ) from e

    if model not in available:
        raise RuntimeError(
            f"Model {model!r} not found. Available: {available}. "
            f"Run `ollama pull {model}` to download it."
        )

    # Кэшируем ТОЛЬКО успешный результат: после падения демона следующая
    # проверка (через TTL) даст честную ошибку, а не закэшированный успех.
    # Для 503 это принципиально — иначе после рестарта Ollama сервис ещё
    # полминуты отвечал бы «всё хорошо» на неработающий демон.
    _LAST_CHECKED[key] = time.monotonic()


def to_dict(obj) -> dict:
    """
    Приводит ответ клиента Ollama к обычному словарю.

    Новые версии клиента отдают pydantic-модели (GenerateResponse и т.п.),
    старые — dict. Адаптер покрывает обе major-версии pydantic:
    v2 (model_dump) и v1 (dict), поэтому код не сломается при обновлении.
    """
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):  # pydantic v2 (клиент ollama 0.3+)
        return obj.model_dump()
    if hasattr(obj, "dict"):  # pydantic v1
        return obj.dict()
    return dict(obj)


class LLMClient:
    """
    Тонкий клиент поверх Ollama: generate() и chat() с понятными ошибками.

    Три инварианта, унаследованных из Недели 3:
      1. temperature=0.0 и seed=42 по умолчанию — детерминированный вывод,
         без него аудит дня не воспроизводим: тот же вопрос должен давать
         тот же ответ при каждом перезапуске сервиса.
      2. check_ollama() перед каждым вызовом (с TTL-кэшем — дёшево).
      3. Любая ошибка Ollama превращается в читаемый RuntimeError.

    Экземпляр переиспользуется между запросами (см. get_generator в
    app/main.py) и безопасен для конкурентных вызовов: состояния, кроме
    неизменяемых model/host, у него нет.
    """

    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST):
        self.model = model
        self.host = host
        # Проверка в конструкторе: клиент, который нельзя использовать,
        # лучше не создавать вовсе. Поэтому app/main.py создаёт его лениво
        # — см. комментарий к get_generator().
        check_ollama(host=host, model=model)
        # ВАЖНО: клиент модуля ollama привязываем к host явно, иначе все
        # вызовы уйдут на localhost по умолчанию, игнорируя self.host.
        self._client = ollama.Client(host=host)

    def generate(self, prompt: str, format: str | None = None, **options) -> str:
        """Генерирует продолжение текста (completion-режим)."""
        check_ollama(host=self.host, model=self.model)
        opts = {"temperature": 0.0, "seed": 42}
        opts.update(options)  # явно переданные опции побеждают дефолты
        kwargs = {"model": self.model, "prompt": prompt, "options": opts}
        if format is not None:
            kwargs["format"] = format
        try:
            r = self._client.generate(**kwargs)
        except Exception as e:
            raise RuntimeError(f"Ollama generate failed: {e}") from e
        return to_dict(r)["response"]

    def chat(self, messages: list[dict], format: str | None = None, **options) -> str:
        """
        Диалоговый режим. RAG использует именно его: системная инструкция
        и контекст должны быть отдельным сообщением с ролью "system",
        иначе модель воспринимает их как обычный текст запроса.
        """
        check_ollama(host=self.host, model=self.model)
        opts = {"temperature": 0.0, "seed": 42}
        opts.update(options)
        kwargs = {"model": self.model, "messages": messages, "options": opts}
        if format is not None:
            kwargs["format"] = format
        try:
            r = self._client.chat(**kwargs)
        except Exception as e:
            raise RuntimeError(f"Ollama chat failed: {e}") from e
        return to_dict(r)["message"]["content"]
