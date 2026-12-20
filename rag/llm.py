"""OpenAI-совместимый клиент для бота (Ollama) и судьи (OpenRouter)."""


class LLMClient:
    """Тонкая обёртка над openai.OpenAI для chat completions.

    Один класс для бота и для судьи: отличаются только base_url, model,
    api_key и флаг think.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        think: bool | None = None,
        timeout: float = 120.0,
    ) -> None:
        """Сохранить настройки и создать openai.OpenAI(base_url=..., api_key=..., timeout=...).

        think:
          None  — параметр не отправляется (судья на OpenRouter);
          False — отключить режим размышлений у бота.
        Для Ollama передавать через extra_body={"think": False}.
        Проверить на своей версии Ollama, что ответ приходит без блока
        <think>...</think>; если блок всё равно есть — вырезать его в chat().
        """
        # TODO: реализовать
        raise NotImplementedError

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        """Отправить список сообщений [{"role": ..., "content": ...}] и вернуть текст ответа.

        temperature=0.0 по умолчанию: тестам нужна воспроизводимость.
        Вернуть строку без пробелов по краям. Пустой ответ модели — ошибка
        (RuntimeError), а не пустая строка.
        """
        # TODO: реализовать
        raise NotImplementedError


def make_bot_client() -> LLMClient:
    """Создать клиент бота из settings: BOT_BASE_URL, BOT_MODEL, BOT_API_KEY, think=False."""
    # TODO: реализовать
    raise NotImplementedError


def make_judge_client() -> LLMClient:
    """Создать клиент судьи из settings: JUDGE_BASE_URL, JUDGE_MODEL, OPENROUTER_API_KEY.

    Если JUDGE_MODEL или OPENROUTER_API_KEY пустые — RuntimeError
    с понятным текстом, что нужно заполнить .env.
    """
    # TODO: реализовать
    raise NotImplementedError
