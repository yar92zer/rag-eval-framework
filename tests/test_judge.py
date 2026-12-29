import json

import pytest

pytestmark = pytest.mark.llm

VERDICTS = ("correct", "partial", "incorrect")


def judge_answer(judge_llm, question: str, expected: str, actual: str) -> dict:
    prompt = (
        "Сравни ответ бота с эталоном по смыслу.\n"
        f"Вопрос: {question}\n"
        f"Эталон: {expected}\n"
        f"Ответ бота: {actual}\n\n"
        "correct: все цифры, сроки и условия из эталона есть и верны.\n"
        "partial: часть верна, но чего-то не хватает.\n"
        "incorrect: есть неверная цифра, срок или условие, либо ответа нет.\n"
        "Лишние детали, которые не противоречат эталону, ошибкой не считай.\n"
        "То, что уже сказано в вопросе, бот повторять не обязан.\n"
        'Верни только JSON: {"verdict": "correct|partial|incorrect", "reason": "почему"}'
    )
    raw = judge_llm.chat([{"role": "user", "content": prompt}])
    data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    if data.get("verdict") not in VERDICTS:
        raise ValueError(f"Непонятный вердикт судьи: {raw}")
    return data


def test_answer_matches_expected(case: dict, ask_cached, judge_llm) -> None:
    question = case["question"]
    expected = case["expected_answer"]
    answer = ask_cached(question)
    result = judge_answer(judge_llm, question, expected, answer.text)
    assert result["verdict"] == "correct", (
        f"{result['verdict']}: {result['reason']}\nБот: {answer.text}"
    )


def test_judge_rejects_wrong_answer(golden_dataset: dict, judge_llm) -> None:
    # Проверка самого судьи: пропустит неверную цифру, вердиктам верить нельзя.
    case = next(c for c in golden_dataset["in_scope"] if c["id"] == "q09")
    expected = case["expected_answer"]
    wrong = expected.replace("17,5", "27,5")
    assert wrong != expected, "Цифра не подменилась"
    result = judge_answer(judge_llm, case["question"], expected, wrong)
    assert result["verdict"] == "incorrect", result["reason"]
