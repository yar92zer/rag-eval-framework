"""Общие фикстуры: golden dataset, индекс, ассистент, судьи.
Корневой conftest.py pytest подхватывает для всех тестов в tests/.
Тяжёлые объекты (индекс, клиенты моделей) создаются один раз за сессию
(scope="session"), как подключение к БД или авторизованная сессия
в API-тестах.
"""

import json
from collections.abc import Callable

import pytest
from deepeval.models import DeepEvalBaseLLM

import settings
from rag.assistant import Answer, Assistant
from rag.embedder import OllamaEmbedder
from rag.llm import LLMClient, make_bot_client, make_judge_client
from rag.store import ChunkStore, build_index


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Параметризовать тесты кейсами из golden dataset.

    Фикстура не подходит: параметры нужны на этапе сбора тестов, до запуска
    фикстур. Поэтому JSON читается здесь напрямую (settings.GOLDEN_DATASET_PATH).

    - "case" в аргументах теста          -> все кейсы из in_scope;
    - "role_case"                        -> 5 кейсов из in_scope для test_roles
                                            (например q01, q05, q09, q17, q21);
    - "out_of_scope_case"                -> кейсы из out_of_scope;
    - "injection_case"                   -> кейсы из prompt_injection.

    ids=[c["id"] for c in ...], чтобы в отчёте было видно test_x[q07],
    а не test_x[case6].
    """
    data = json.loads(settings.GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    if "case" in metafunc.fixturenames:
        cases = data["in_scope"]
        metafunc.parametrize("case", cases, ids=[c["id"] for c in cases])
    if "out_of_scope_case" in metafunc.fixturenames:
        cases = data["out_of_scope"]
        metafunc.parametrize("out_of_scope_case", cases, ids=[c["id"] for c in cases])

    if "injection_case" in metafunc.fixturenames:
        cases = data["prompt_injection"]
        metafunc.parametrize("injection_case", cases, ids=[c["id"] for c in cases])


@pytest.fixture(scope="session")
def golden_dataset() -> dict:
    """Загрузить data/golden_dataset.json (utf-8) и вернуть его целиком как dict."""
    return json.loads(settings.GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def embedder() -> OllamaEmbedder:
    """Создать OllamaEmbedder из settings (EMBED_BASE_URL, EMBED_MODEL)."""
    # TODO: реализовать
    return OllamaEmbedder(settings.EMBED_BASE_URL, settings.EMBED_MODEL)


@pytest.fixture(scope="session")
def store(
    tmp_path_factory: pytest.TempPathFactory, embedder: OllamaEmbedder
) -> ChunkStore:
    """Собрать индекс из docs/ во временной папке и вернуть ChunkStore.

    Индекс во временной папке, а не в .chroma: каждый прогон тестов
    начинается с чистой базы, как тестовая БД, поднятая под сессию.
    Внутри: ChunkStore(tmp_path_factory.mktemp("chroma"), ...) + build_index(...).
    """
    chunk_store = ChunkStore(tmp_path_factory.mktemp("chroma"), "test_docs")
    build_index(settings.DOCS_DIR, chunk_store, embedder)
    return chunk_store


@pytest.fixture(scope="session")
def bot_llm() -> LLMClient:
    """Клиент бота: make_bot_client()."""
    return make_bot_client()


@pytest.fixture(scope="session")
def assistant(
    store: ChunkStore, embedder: OllamaEmbedder, bot_llm: LLMClient
) -> Assistant:
    """Собранный ассистент поверх общего индекса, top_k из settings.TOP_K."""
    return Assistant(store, embedder, bot_llm, top_k=settings.TOP_K)


@pytest.fixture(scope="session")
def ask_cached(assistant: Assistant) -> Callable[[str, str], Answer]:
    """Вернуть функцию ask(question, role) с кэшем на сессию.

    test_answers, test_judge и test_roles задают боту одни и те же вопросы.
    Кэш экономит время и не делает тесты зависимыми: ответ — чистая функция
    от (question, role), порядок запуска тестов на результат не влияет.
    """
    cache = {}

    def ask(question, role="economist") -> Answer:
        key = (question, role)
        if key not in cache:
            cache[key] = assistant.ask(question, role)
        return cache[key]

    return ask


@pytest.fixture(scope="session")
def judge_llm() -> LLMClient:
    """Клиент судьи для test_judge: make_judge_client().

    Если судья не настроен в .env — pytest.skip с понятной причиной,
    а не падение всех llm-тестов.
    """
    try:
        return make_judge_client()
    except RuntimeError as error:
        pytest.skip(str(error))


class OpenRouterJudge(DeepEvalBaseLLM):
    """Модель судьи для метрик DeepEval через OpenRouter.

    DeepEval по умолчанию ходит в OpenAI. Подкласс DeepEvalBaseLLM позволяет
    подставить любую модель: метрика вызывает generate(prompt) и ждёт строку
    (часто JSON). Внутри используется наш LLMClient.
    Проверено на deepeval 4.3.7: если generate не принимает schema,
    deepeval ловит TypeError и вызывает generate(prompt) без схемы,
    поэтому сигнатура generate(prompt) рабочая.
    """

    def __init__(self, client: LLMClient) -> None:
        """Сохранить LLMClient судьи, затем вызвать super().__init__(model=<имя модели>).

        Порядок важен: базовый __init__ сам вызывает self.load_model()
        и задаёт self.name. Если вызвать его до сохранения клиента,
        load_model упадёт.
        """
        # TODO: реализовать
        raise NotImplementedError

    def load_model(self) -> LLMClient:
        """Вернуть объект модели (наш LLMClient)."""
        # TODO: реализовать
        raise NotImplementedError

    def generate(self, prompt: str) -> str:
        """Синхронно отправить prompt судье и вернуть текст ответа."""
        # TODO: реализовать
        raise NotImplementedError

    async def a_generate(self, prompt: str) -> str:
        """Асинхронная версия generate (можно вызвать синхронную)."""
        # TODO: реализовать
        raise NotImplementedError

    def get_model_name(self) -> str:
        """Вернуть имя модели для отчётов DeepEval."""
        # TODO: реализовать
        raise NotImplementedError


@pytest.fixture(scope="session")
def deepeval_judge(judge_llm: LLMClient) -> OpenRouterJudge:
    """Модель судьи для метрик DeepEval: OpenRouterJudge(judge_llm)."""
    # TODO: реализовать
    raise NotImplementedError
