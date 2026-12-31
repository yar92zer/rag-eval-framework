import pytest

import settings
from rag.chunker import chunk_documents

pytestmark = pytest.mark.retrieval


def test_chunks_have_metadata() -> None:
    for chunk in chunk_documents(settings.DOCS_DIR):
        assert chunk.doc and chunk.section and chunk.text, f"Пустое поле: {chunk.id}"


def test_every_golden_section_exists(golden_dataset: dict) -> None:
    sections = {(c.doc, c.section) for c in chunk_documents(settings.DOCS_DIR)}
    for case in golden_dataset["in_scope"]:
        assert (case["source_doc"], case["source_section"]) in sections, case["id"]


def test_index_contains_all_chunks(store) -> None:
    assert store.count() == len(chunk_documents(settings.DOCS_DIR))


def test_source_section_in_top3(case: dict, store, embedder) -> None:
    query = embedder.embed_query(case["question"])
    results = store.search(query, k=3)
    found = [(r.chunk.doc, r.chunk.section) for r in results]
    expected = (case["source_doc"], case["source_section"])
    assert expected in found, f"Ждали {expected}, нашли {found}"
