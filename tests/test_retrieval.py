"""Тесты поиска: нужный кусок попадает в топ-3. LLM не вызывается.

Аналогия: это unit/интеграционные тесты слоя данных до того, как
проверять API целиком. Если поиск не нашёл нужный раздел, бот
не ответит правильно, и метрики ответа упадут уже не по вине LLM.
"""

import pytest

pytestmark = pytest.mark.retrieval


def test_chunks_have_metadata() -> None:
    """Каждый кусок из chunk_documents(settings.DOCS_DIR) имеет непустые doc, section и text.

    Без Ollama: только нарезка. Дополнительно проверить, что id уникальны.
    """
    # TODO: реализовать
    raise NotImplementedError


def test_every_golden_section_exists(golden_dataset: dict) -> None:
    """Каждая пара (source_doc, source_section) из in_scope есть среди кусков chunk_documents.

    Ловит опечатку в датасете или переименованный раздел в документе
    раньше, чем это станет непонятным падением поиска.
    """
    # TODO: реализовать
    raise NotImplementedError


def test_index_contains_all_chunks(store) -> None:
    """store.count() равно количеству кусков из chunk_documents(settings.DOCS_DIR)."""
    # TODO: реализовать
    raise NotImplementedError


def test_source_section_in_top3(case: dict, store, embedder) -> None:
    """Для вопроса из golden dataset кусок (source_doc, source_section) входит в топ-3 поиска.

    embed_query(case["question"]) -> store.search(k=3).
    В сообщении ассерта показать, что нашлось вместо нужного (doc::section),
    чтобы падение читалось без отладчика.
    """
    query= embedder.embed_query(case["question"])
    results = store.search(query, k=3)
    found = [(r.chunk.doc, r.chunk.section)for r in results]
    expected = (case["source_doc"], case["source_section"])
    assert expected in found, f"Ждали {expected}, нашли {found}"
