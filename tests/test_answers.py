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
    answer = ask_cached(case["question"])
    test_case = LLMTestCase(input=case["question"], actual_output=answer.text)
    metric = AnswerRelevancyMetric(
        threshold=THRESHOLD, model=deepeval_judge, async_mode=False
    )
    metric.measure(test_case)
    assert metric.score >= THRESHOLD, f"{metric.score}: {metric.reason}"


def test_contextual_recall(case: dict, ask_cached, deepeval_judge) -> None:
    answer = ask_cached(case["question"])
    test_case = LLMTestCase(
        input=case["question"],
        actual_output=answer.text,
        expected_output=case["expected_answer"],
        retrieval_context=[r.chunk.text for r in answer.contexts],
    )
    metric = ContextualRecallMetric(
        threshold=THRESHOLD, model=deepeval_judge, async_mode=False
    )
    metric.measure(test_case)
    assert metric.score >= THRESHOLD, f"{metric.score}: {metric.reason}"
