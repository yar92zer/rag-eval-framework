"""Эмбеддинги через Ollama (модель nomic-embed-text)."""


class OllamaEmbedder:
    """Превращает текст в вектор через OpenAI-совместимый эндпоинт Ollama /v1/embeddings.

    Важно для nomic-embed-text: модель обучена с префиксами задачи.
    Документы кодируются с "search_document: ", запросы с "search_query: ".
    Без префиксов качество поиска заметно падает.
    """

    DOCUMENT_PREFIX = "search_document: "
    QUERY_PREFIX = "search_query: "

    def __init__(self, base_url: str, model: str, api_key: str = "ollama") -> None:
        """Сохранить настройки и создать клиент openai.OpenAI(base_url=..., api_key=...)."""
        # TODO: реализовать
        raise NotImplementedError

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Получить эмбеддинги для списка текстов документов.

        Добавить DOCUMENT_PREFIX к каждому тексту, отправить одним батчем
        (client.embeddings.create(model=..., input=[...])).
        Вернуть список векторов в том же порядке, что и texts.
        Пустой список на входе — пустой список на выходе, без запроса.
        """
        # TODO: реализовать
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        """Получить эмбеддинг поискового запроса с QUERY_PREFIX.

        Вернуть один вектор.
        """
        # TODO: реализовать
        raise NotImplementedError
