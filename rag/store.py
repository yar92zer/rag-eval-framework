from dataclasses import dataclass
from pathlib import Path

import chromadb

from rag.chunker import Chunk, chunk_documents
from rag.embedder import OllamaEmbedder


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    distance: float


class ChunkStore:
    def __init__(self, path: Path, collection_name: str) -> None:
        self.name = collection_name
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            self.name, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Количество кусков и векторов не совпадает")
        # upsert, а не add: add молча оставляет старый текст для существующего id.
        self.collection.upsert(
            ids=[chunk.id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {"doc": chunk.doc, "section": chunk.section} for chunk in chunks
            ],
        )

    def search(self, query_embedding: list[float], k: int = 3) -> list[SearchResult]:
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
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection(self.name)
        self.collection = self.client.get_or_create_collection(
            self.name, metadata={"hnsw:space": "cosine"}
        )


def build_index(docs_dir: Path, store: ChunkStore, embedder: OllamaEmbedder) -> int:
    # Без сброса в индексе останутся удалённые и переименованные разделы.
    store.reset()
    chunks = chunk_documents(docs_dir)
    embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
    store.add(chunks, embeddings)
    return store.count()
