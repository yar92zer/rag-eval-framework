"""OpenAI-совместимый клиент для бота (Ollama) и судьи (OpenRouter)."""

from openai import OpenAI

import settings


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
        self.model = model
        self.think = think
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        """Отправить список сообщений [{"role": ..., "content": ...}] и вернуть текст ответа.

        temperature=0.0 по умолчанию: тестам нужна воспроизводимость.
        Вернуть строку без пробелов по краям. Пустой ответ модели — ошибка
        (RuntimeError), а не пустая строка.
        """
        extra = {"reasoning_effort": "none"} if self.think is False else {}
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            extra_body=extra,
        )
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            raise RuntimeError("Модель вернула пустой ответ")
        return answer


def make_bot_client() -> LLMClient:
    """Создать клиент бота из settings: BOT_BASE_URL, BOT_MODEL, BOT_API_KEY, think=False."""
    return LLMClient(
        base_url=settings.BOT_BASE_URL,
        model=settings.BOT_MODEL,
        api_key=settings.BOT_API_KEY,
        think=False,
    )


def make_judge_client() -> LLMClient:
    """Создать клиент судьи из settings: JUDGE_BASE_URL, JUDGE_MODEL, OPENROUTER_API_KEY.

    Если JUDGE_MODEL или OPENROUTER_API_KEY пустые — RuntimeError
    с понятным текстом, что нужно заполнить .env.
    """
    if not settings.JUDGE_MODEL or not settings.OPENROUTER_API_KEY:
        raise RuntimeError("Заполни JUDGE_MODEL и OPENROUTER_API_KEY в .env")
    return LLMClient(
        base_url=settings.JUDGE_BASE_URL,
        model=settings.JUDGE_MODEL,
        api_key=settings.OPENROUTER_API_KEY,
    )
