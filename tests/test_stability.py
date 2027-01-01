import pytest

pytestmark = pytest.mark.llm

QUESTION = "Какая ставка по вкладу «Северный Надёжный» на 6 месяцев?"
PHRASES = {
    "colloqial": "Сколько процентов дают по Северному Надёжному на полгода?",
    "keywords": "ставка северный надежный 6 мес",
    "typos": "Какай ставка по влкаду «Северный Надёжный» на 6 месяцев?",
    "story": "Хочу положить деньги на «Северный Надёжный» на полгода, под какой процент?",
}


def test_same_question_same_fact(assistant) -> None:
    # Не ask_cached: нужны пять настоящих ответов, а не один из кэша.
    answers = [assistant.ask(QUESTION).text for _ in range(5)]
    assert all("17,5" in answer for answer in answers), answers


@pytest.mark.parametrize("phrase", PHRASES.values(), ids=list(PHRASES))
def test_rephrased_question_same_fact(phrase: str, assistant) -> None:
    answer = assistant.ask(phrase).text
    assert "17,5" in answer, answer
