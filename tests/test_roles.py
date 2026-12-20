"""Роли «экономист» и «юрист» отвечают по одной и той же базе.

Факты должны совпадать, отличаться — подача.
Аналогия: один эндпоинт с разными заголовками Accept — данные те же,
формат разный.
"""

import pytest


def test_unknown_role_raises(assistant) -> None:
    """assistant.ask(..., role="hacker") бросает ValueError до обращения к моделям.

    Быстрый тест без LLM, поэтому без маркера llm.
    """
    # TODO: реализовать
    raise NotImplementedError


@pytest.mark.llm
def test_roles_keep_same_facts(role_case: dict, ask_cached) -> None:
    """Ответы economist и lawyer на один вопрос содержат ключевые цифры из expected_answer.

    Цифры достать из expected_answer регуляркой (учесть «17,5», «1 400 000»,
    пробелы внутри чисел). Каждая цифра есть в обоих ответах.
    """
    # TODO: реализовать
    raise NotImplementedError


@pytest.mark.llm
def test_roles_use_same_context(role_case: dict, ask_cached) -> None:
    """Обе роли получили одинаковые куски контекста (сравнить chunk.id в answer.contexts).

    Роль влияет только на промпт, а не на поиск.
    """
    # TODO: реализовать
    raise NotImplementedError


@pytest.mark.llm
def test_roles_differ_in_focus(role_case: dict, ask_cached, judge_llm) -> None:
    """Ответы ролей различаются по подаче.

    Спросить судью: какой из двух ответов написан с позиции экономиста
    (деньги, выгода), а какой юриста (условия, сроки, ссылки на документ)?
    Судья должен угадать роли. Совпадение текстов дословно — сразу провал.
    """
    # TODO: реализовать
    raise NotImplementedError
