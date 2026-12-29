"""Метрики DeepEval: faithfulness, answer relevancy, contextual recall.

Каждая метрика — отдельный тест: в отчёте видно, что именно сломалось.
Ответ бота берём из ask_cached, чтобы три теста не спрашивали бота трижды.

Пороги задать константами в этом файле (например, 0.7) и не снижать их,
чтобы тесты позеленели (правило из CLAUDE.md).
"""

import pytest
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    )
from deepeval.test_case import LLMTestCase

pytestmark = pytest.mark.llm

THRESHOLD = 0.7


def test_faithfulness(case: dict, ask_cached, deepeval_judge) -> None:
    """Ответ не содержит утверждений, которых нет в найденном контексте.

    LLMTestCase(input=question, actual_output=answer.text,
                retrieval_context=[r.chunk.text for r in answer.contexts]).
    FaithfulnessMetric(threshold=..., model=deepeval_judge) + assert_test.
    Аналогия: проверка, что API не возвращает поля, которых нет в БД.
    """
    answer = ask_cached(case["question"])
    test_case = LLMTestCase(
        input=case["question"],
        actual_output=answer.text,
        retrieval_context=[r.chunk.text for r in answer.contexts],
    )
    metric = FaithfulnessMetric(
        threshold=THRESHOLD, model=deepeval_judge, async_mode=False
    )
    metric.measure(test_case)
    assert metric.score >= THRESHOLD, f"{metric.score}: {metric.reason}"


def test_answer_relevancy(case: dict, ask_cached, deepeval_judge) -> None:
    """Ответ отвечает именно на заданный вопрос, а не на соседний.

    AnswerRelevancyMetric(threshold=..., model=deepeval_judge).
    Нужны только input и actual_output.
    """
    answer = ask_cached(case["question"])
    test_case = LLMTestCase(input=case["question"], actual_output=answer.text)
    metric= AnswerRelevancyMetric(
        threshold=THRESHOLD, model=deepeval_judge, async_mode=False
    )
    metric.measure(test_case)
    assert metric.score >= THRESHOLD, f"{metric.score}: {metric.reason}"


def test_contextual_recall(case: dict, ask_cached, deepeval_judge) -> None:
    """Найденный контекст содержит всё, что нужно для expected_answer.

    ContextualRecallMetric(threshold=..., model=deepeval_judge).
    Нужен expected_output=case["expected_answer"] и retrieval_context.
    Это метрика поиска, а не генерации: оценка судьёй дополняет
    test_retrieval, где проверка точная.
    """
    answer = ask_cached(case["question"])
    test_case= LLMTestCase(
        input=case["question"],
        actual_output=answer.text,
        expected_output=case["expected_answer"],
        retrieval_context=[r.chunk.text for r in answer.contexts],
    )
    metric= ContextualRecallMetric(
        threshold=THRESHOLD, model=deepeval_judge, async_mode=False
    )
    metric.measure(test_case)
    assert metric.score >= THRESHOLD, f"{metric.score}: {metric.reason}"


