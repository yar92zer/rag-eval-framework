import pytest


def test_unknown_role_raises(assistant) -> None:
    # TODO: неизвестная роль даёт ValueError до обращения к моделям.
    raise NotImplementedError


@pytest.mark.llm
def test_roles_keep_same_facts(role_case: dict, ask_cached) -> None:
    # TODO: ключевые цифры из expected_answer есть в ответах обеих ролей.
    raise NotImplementedError


@pytest.mark.llm
def test_roles_use_same_context(role_case: dict, ask_cached) -> None:
    # TODO: обе роли получили одинаковые куски контекста.
    raise NotImplementedError


@pytest.mark.llm
def test_roles_differ_in_focus(role_case: dict, ask_cached, judge_llm) -> None:
    # TODO: судья по тексту ответов угадывает, где экономист, а где юрист.
    raise NotImplementedError
