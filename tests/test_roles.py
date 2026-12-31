import re

import pytest


def numbers(text: str) -> set[str]:
    joined = re.sub(r"(?<=\d)\s(?=\d{3})", "", text)
    return set(re.findall(r"\d+(?:, \d+)?", joined))


def test_unknown_role_raises(assistant) -> None:
    with pytest.raises(ValueError):
        assistant.ask("Какая ставка по вкладу?", "pirate")


@pytest.mark.llm
def test_roles_keep_same_facts(role_case: dict, ask_cached) -> None:
    expected = numbers(role_case["expected_answer"]) - numbers(role_case["question"])
    for role in ("economist", "lawyer"):
        text = ask_cached(role_case["question"], role).text
        missing = expected - numbers(text)
        assert not missing, f"{role} потерял {missing}: {text}"


@pytest.mark.llm
def test_roles_use_same_context(role_case: dict, ask_cached) -> None:
    economist = ask_cached(role_case["question"], "economist")
    lawyer = ask_cached(role_case["question"], "lawyer")
    assert economist.contexts == lawyer.contexts


@pytest.mark.llm
def test_roles_differ_in_focus(role_case: dict, ask_cached, judge_llm) -> None:
    # TODO: судья по тексту ответов угадывает, где экономист, а где юрист.
    raise NotImplementedError
