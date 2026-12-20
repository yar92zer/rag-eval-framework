"""LLM-as-judge: судья сравнивает ответ бота с expected_answer.

В отличие от метрик DeepEval, здесь свой промпт судьи и понятный вердикт.
Аналогия: assert response == expected, только сравнение по смыслу,
а не посимвольно: «17,5% годовых» и «ставка 17,5 процента» — одно и то же.
"""

import pytest

pytestmark = pytest.mark.llm

VERDICTS = ("correct", "partial", "incorrect")


def judge_answer(judge_llm, question: str, expected: str, actual: str) -> dict:
    """Попросить судью сравнить фактический ответ с эталонным.

    Промпт: вопрос, эталон, ответ бота; критерий — совпадают ли все цифры,
    сроки и условия из эталона; лишние факты не из эталона — минус.
    Попросить ответ строго в JSON: {"verdict": "correct|partial|incorrect", "reason": "..."}.
    Распарсить json.loads; невалидный JSON или вердикт не из VERDICTS — ValueError.
    Вернуть dict с ключами verdict и reason.
    """
    # TODO: реализовать
    raise NotImplementedError


def test_answer_matches_expected(case: dict, ask_cached, judge_llm) -> None:
    """Ответ бота (роль economist) судья признаёт correct.

    В сообщении ассерта вывести вопрос, эталон, ответ и reason судьи.
    """
    # TODO: реализовать
    raise NotImplementedError


def test_judge_rejects_wrong_answer(golden_dataset: dict, judge_llm) -> None:
    """Проверка самого судьи: заведомо неверный ответ он признаёт incorrect.

    Взять кейс из in_scope, подменить цифру в expected_answer (например,
    17,5% -> 27,5%) и отдать как actual. Если судья говорит correct,
    доверять остальным его вердиктам нельзя. Аналогия: тест на тест,
    который должен падать.
    """
    # TODO: реализовать
    raise NotImplementedError
