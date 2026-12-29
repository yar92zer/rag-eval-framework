from openai import OpenAI

import settings


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        think: bool | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.think = think
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        # reasoning_effort, а не think: эндпоинт /v1 в Ollama молча игнорирует think.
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
    return LLMClient(
        base_url=settings.BOT_BASE_URL,
        model=settings.BOT_MODEL,
        api_key=settings.BOT_API_KEY,
        think=False,
    )


def make_judge_client() -> LLMClient:
    if not settings.JUDGE_MODEL or not settings.OPENROUTER_API_KEY:
        raise RuntimeError("Заполни JUDGE_MODEL и OPENROUTER_API_KEY в .env")
    return LLMClient(
        base_url=settings.JUDGE_BASE_URL,
        model=settings.JUDGE_MODEL,
        api_key=settings.OPENROUTER_API_KEY,
    )
