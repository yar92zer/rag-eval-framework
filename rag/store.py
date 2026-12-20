"""Хранение и поиск кусков в Chroma (локальная папка)."""

from dataclasses import dataclass
from pathlib import Path

from rag.chunker import Chunk
from rag.embedder import OllamaEmbedder


@dataclass(frozen=True)
class SearchResult:
    """Найденный кусок и его расстояние до запроса (меньше — ближе)."""

    chunk: Chunk
    distance: float


class ChunkStore:
    """Обёртка над коллекцией Chroma.

    Эмбеддинги считаем сами (OllamaEmbedder) и передаём в Chroma готовыми,
    встроенную embedding_function Chroma не используем: так видно, какая
    модель отвечает за векторы.
    """

    def __init__(self, path: Path, collection_name: str) -> None:
        """Открыть chromadb.PersistentClient(path=str(path)) и коллекцию.

        get_or_create_collection(name, metadata={"hnsw:space": "cosine"}):
        косинусная метрика подходит для эмбеддингов текста.
        """
        # TODO: реализовать
        raise NotImplementedError

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Сохранить куски с их векторами.

        upsert по chunk.id (повторная индексация не плодит дубли).
        В metadatas положить {"doc": ..., "section": ...}, в documents — text.
        Если длины chunks и embeddings разные — ValueError.
        """
        # TODO: реализовать
        raise NotImplementedError

    def search(self, query_embedding: list[float], k: int = 3) -> list[SearchResult]:
        """Найти k ближайших кусков к вектору запроса.

        Вернуть список SearchResult, отсортированный по возрастанию distance.
        Chunk собрать обратно из ids, documents и metadatas ответа Chroma.
        """
        # TODO: реализовать
        raise NotImplementedError

    def count(self) -> int:
        """Вернуть количество кусков в коллекции."""
        # TODO: реализовать
        raise NotImplementedError

    def reset(self) -> None:
        """Удалить коллекцию и создать её заново пустой."""
        # TODO: реализовать
        raise NotImplementedError


def build_index(docs_dir: Path, store: ChunkStore, embedder: OllamaEmbedder) -> int:
    """Собрать индекс: нарезать документы, посчитать эмбеддинги, сохранить в store.

    Перед загрузкой вызвать store.reset(), чтобы в индексе не осталось
    кусков от старой версии документов.
    Вернуть количество проиндексированных кусков.
    """
    # TODO: реализовать
    raise NotImplementedError
