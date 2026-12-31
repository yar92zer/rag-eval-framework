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
    # Не фикстура: параметры нужны на этапе сбора тестов, до запуска фикстур.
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

    if "role_case" in metafunc.fixturenames:
        ids = ["q01", "q05", "q09", "q17", "q21"]
        cases = [c for c in data["in_scope"] if c["id"] in ids]
        metafunc.parametrize("role_case", cases, ids=ids)


@pytest.fixture(scope="session")
def golden_dataset() -> dict:
    return json.loads(settings.GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def embedder() -> OllamaEmbedder:
    return OllamaEmbedder(settings.EMBED_BASE_URL, settings.EMBED_MODEL)


@pytest.fixture(scope="session")
def store(
    tmp_path_factory: pytest.TempPathFactory, embedder: OllamaEmbedder
) -> ChunkStore:
    # Временная папка: каждый прогон начинается с чистой базы.
    chunk_store = ChunkStore(tmp_path_factory.mktemp("chroma"), "test_docs")
    build_index(settings.DOCS_DIR, chunk_store, embedder)
    return chunk_store


@pytest.fixture(scope="session")
def bot_llm() -> LLMClient:
    return make_bot_client()


@pytest.fixture(scope="session")
def assistant(
    store: ChunkStore, embedder: OllamaEmbedder, bot_llm: LLMClient
) -> Assistant:
    return Assistant(store, embedder, bot_llm, top_k=settings.TOP_K)


@pytest.fixture(scope="session")
def ask_cached(assistant: Assistant) -> Callable[[str, str], Answer]:
    # Тесты задают одни и те же вопросы, кэш экономит медленные вызовы модели.
    cache = {}

    def ask(question, role="economist") -> Answer:
        key = (question, role)
        if key not in cache:
            cache[key] = assistant.ask(question, role)
        return cache[key]

    return ask


@pytest.fixture(scope="session")
def judge_llm() -> LLMClient:
    try:
        return make_judge_client()
    except RuntimeError as error:
        pytest.skip(str(error))


class OpenRouterJudge(DeepEvalBaseLLM):
    def __init__(self, client: LLMClient) -> None:
        # Клиент сохраняем до super(): базовый __init__ сразу вызывает load_model().
        self.client = client
        super().__init__(model=client.model)

    def load_model(self) -> LLMClient:
        return self.client

    def generate(self, prompt: str) -> str:
        # Без schema: deepeval 4.3.7 ловит TypeError и повторяет вызов без схемы.
        return self.client.chat([{"role": "user", "content": prompt}])

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return self.client.model


@pytest.fixture(scope="session")
def deepeval_judge(judge_llm: LLMClient) -> OpenRouterJudge:
    return OpenRouterJudge(judge_llm)
