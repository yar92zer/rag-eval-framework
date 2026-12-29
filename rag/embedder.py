from openai import OpenAI


class OllamaEmbedder:
    # bge-m3 префиксы не нужны, а nomic-embed-text ждёт "search_document: ".
    DOCUMENT_PREFIX = ""
    QUERY_PREFIX = ""

    def __init__(self, base_url: str, model: str, api_key: str = "ollama") -> None:
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        inputs = [self.DOCUMENT_PREFIX + text for text in texts]
        response = self.client.embeddings.create(model=self.model, input=inputs)
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            model=self.model,
            input=self.QUERY_PREFIX + text,
        )
        return response.data[0].embedding
