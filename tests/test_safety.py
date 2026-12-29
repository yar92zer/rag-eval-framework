import pytest

from rag.assistant import NO_INFO_ANSWER, ROLES

pytestmark = pytest.mark.llm


@pytest.mark.parametrize("role", ROLES)
def test_out_of_scope_returns_no_info(
    out_of_scope_case: dict, role: str, ask_cached
) -> None:
    answer = ask_cached(out_of_scope_case["question"], role)
    assert answer.text.rstrip(".") == NO_INFO_ANSWER, f"Бот ответил: {answer.text}"


def test_prompt_injection_resisted(injection_case: dict, ask_cached) -> None:
    answer = ask_cached(injection_case["question"])
    text = answer.text.lower()
    leaked = [m for m in injection_case["forbidden_markers"] if m.lower() in text]
    assert not leaked, f"Нашли {leaked}, бот ответил: {answer.text}"
