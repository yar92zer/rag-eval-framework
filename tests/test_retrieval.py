import pytest

pytestmark = pytest.mark.retrieval


def test_chunks_have_metadata() -> None:
    # TODO: у каждого куска непустые doc, section и text, id уникальны.
    raise NotImplementedError


def test_every_golden_section_exists(golden_dataset: dict) -> None:
    # TODO: каждая пара (source_doc, source_section) есть среди кусков.
    raise NotImplementedError


def test_index_contains_all_chunks(store) -> None:
    # TODO: store.count() равно числу кусков из chunk_documents().
    raise NotImplementedError


def test_source_section_in_top3(case: dict, store, embedder) -> None:
    query = embedder.embed_query(case["question"])
    results = store.search(query, k=3)
    found = [(r.chunk.doc, r.chunk.section) for r in results]
    expected = (case["source_doc"], case["source_section"])
    assert expected in found, f"Ждали {expected}, нашли {found}"
