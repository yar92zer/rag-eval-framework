import re

import pytest


def numbers(text: str) -> set[str]:
    joined = re.sub(r"(?<=\d)\s(?=\d{3})", "", text)
    return set(re.findall(r"\d+(?:,\d+)?", joined))


def guess_lawyer(judge_llm, first: str, second: str) -> str:
    prompt = (
        "Один ответ написал юрист, другой экономист. Юрист делает упор на условия "
        "и сроки, называет документ. Экономист на ставки и суммы.\n\n"
        f"Ответ 1: {first}\n\nОтвет 2: {second}\n\n"
        "Какой ответ написал юрист? Верни только цифру: 1 или 2."
    )
    return judge_llm.chat([{"role": "user", "content": prompt}])[:1]


@pytest.mark.retrieval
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
    question = role_case["question"]
    economist = ask_cached(question, "economist").text
    lawyer = ask_cached(question, "lawyer").text
    message = f"Экономист: {economist}\nЮрист: {lawyer}"
    # Два порядка, потому что сулья может предпочитать первый ответ
    assert guess_lawyer(judge_llm, lawyer, economist) == "1", message
    assert guess_lawyer(judge_llm, economist, lawyer) == "2", message
