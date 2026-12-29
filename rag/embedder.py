"""Эмбеддинги через Ollama (модель nomic-embed-text)."""

from openai import OpenAI



class OllamaEmbedder:
    """Превращает текст в вектор через OpenAI-совместимый эндпоинт Ollama /v1/embeddings.

    Важно для nomic-embed-text: модель обучена с префиксами задачи.
    Документы кодируются с "search_document: ", запросы с "search_query: ".
    Без префиксов качество поиска заметно падает.
    """
    # bge-m3 работает без префиксов, они нужны только nomic-embed-text
    DOCUMENT_PREFIX = ""
    QUERY_PREFIX = ""

    def __init__(self, base_url: str, model: str, api_key: str = "ollama") -> None:
        """Сохранить настройки и создать клиент openai.OpenAI(base_url=..., api_key=...)."""
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Получить эмбеддинги для списка текстов документов.

        Добавить DOCUMENT_PREFIX к каждому тексту, отправить одним батчем
        (client.embeddings.create(model=..., input=[...])).
        Вернуть список векторов в том же порядке, что и texts.
        Пустой список на входе — пустой список на выходе, без запроса.
        """
        if not texts:
            return []
        inputs = [self.DOCUMENT_PREFIX + text for text in texts]
        response = self.client.embeddings.create(model=self.model, input=inputs)
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        """Получить эмбеддинг поискового запроса с QUERY_PREFIX.

        Вернуть один вектор.
        """
        response = self.client.embeddings.create(
            model=self.model,
            input=self.QUERY_PREFIX + text,
        )
        return response.data[0].embedding
