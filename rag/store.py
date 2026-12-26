"""Хранение и поиск кусков в Chroma (локальная папка)."""

from dataclasses import dataclass
from pathlib import Path

import chromadb

from rag.chunker import Chunk, chunk_documents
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
        self.name = collection_name
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            self.name, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Сохранить куски с их векторами.

        upsert по chunk.id (повторная индексация не плодит дубли).
        В metadatas положить {"doc": ..., "section": ...}, в documents — text.
        Если длины chunks и embeddings разные — ValueError.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Количество кусков и векторов не совпадает")
        self.collection.upsert(
            ids=[chunk.id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {"doc": chunk.doc, "section": chunk.section} for chunk in chunks
            ],
        )

    def search(self, query_embedding: list[float], k: int = 3) -> list[SearchResult]:
        """Найти k ближайших кусков к вектору запроса.

        Вернуть список SearchResult, отсортированный по возрастанию distance.
        Chunk собрать обратно из ids, documents и metadatas ответа Chroma.
        """
        response = self.collection.query(
            query_embeddings=[query_embedding], n_results=k
        )
        results = []
        for chunk_id, text, meta, distance in zip(
            response["ids"][0],
            response["documents"][0],
            response["metadatas"][0],
            response["distances"][0],
        ):
            chunk = Chunk(
                id=chunk_id, text=text, doc=meta["doc"], section=meta["section"]
            )
            results.append(SearchResult(chunk=chunk, distance=distance))
        return results

    def count(self) -> int:
        """Вернуть количество кусков в коллекции."""
        return self.collection.count()

    def reset(self) -> None:
        """Удалить коллекцию и создать её заново пустой."""
        self.client.delete_collection(self.name)
        self.collection = self.client.get_or_create_collection(
            self.name, metadata={"hnsw:space": "cosine"}
        )


def build_index(docs_dir: Path, store: ChunkStore, embedder: OllamaEmbedder) -> int:
    """Собрать индекс: нарезать документы, посчитать эмбеддинги, сохранить в store.

    Перед загрузкой вызвать store.reset(), чтобы в индексе не осталось
    кусков от старой версии документов.
    Вернуть количество проиндексированных кусков.
    """
    store.reset()
    chunks = chunk_documents(docs_dir)
    embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
    store.add(chunks, embeddings)
    return store.count()
