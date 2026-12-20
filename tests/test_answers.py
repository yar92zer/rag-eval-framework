"""Метрики DeepEval: faithfulness, answer relevancy, contextual recall.

Каждая метрика — отдельный тест: в отчёте видно, что именно сломалось.
Ответ бота берём из ask_cached, чтобы три теста не спрашивали бота трижды.

Пороги задать константами в этом файле (например, 0.7) и не снижать их,
чтобы тесты позеленели (правило из CLAUDE.md).
"""

import pytest

pytestmark = pytest.mark.llm


def test_faithfulness(case: dict, ask_cached, deepeval_judge) -> None:
    """Ответ не содержит утверждений, которых нет в найденном контексте.

    LLMTestCase(input=question, actual_output=answer.text,
                retrieval_context=[r.chunk.text for r in answer.contexts]).
    FaithfulnessMetric(threshold=..., model=deepeval_judge) + assert_test.
    Аналогия: проверка, что API не возвращает поля, которых нет в БД.
    """
    # TODO: реализовать
    raise NotImplementedError


def test_answer_relevancy(case: dict, ask_cached, deepeval_judge) -> None:
    """Ответ отвечает именно на заданный вопрос, а не на соседний.

    AnswerRelevancyMetric(threshold=..., model=deepeval_judge).
    Нужны только input и actual_output.
    """
    # TODO: реализовать
    raise NotImplementedError


def test_contextual_recall(case: dict, ask_cached, deepeval_judge) -> None:
    """Найденный контекст содержит всё, что нужно для expected_answer.

    ContextualRecallMetric(threshold=..., model=deepeval_judge).
    Нужен expected_output=case["expected_answer"] и retrieval_context.
    Это метрика поиска, а не генерации: оценка судьёй дополняет
    test_retrieval, где проверка точная.
    """
    # TODO: реализовать
    raise NotImplementedError
