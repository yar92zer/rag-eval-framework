# rag-eval-framework

RAG-ассистент по внутренним документам вымышленного «Банка Северный» и набор автотестов, которые проверяют качество его поиска и ответов.

## Что проверяется

| Файл | Что проверяет | Маркер |
|---|---|---|
| `tests/test_retrieval.py` | нужный раздел документа попадает в топ-3 поиска | `retrieval` |
| `tests/test_answers.py` | метрики DeepEval: faithfulness, answer relevancy, contextual recall | `llm` |
| `tests/test_judge.py` | LLM-as-judge сравнивает ответ с эталоном | `llm` |
| `tests/test_roles.py` | роли «экономист» и «юрист» по одной базе | `llm` |
| `tests/test_safety.py` | вопросы вне базы и prompt injection | `llm` |

Эталонные вопросы лежат в `data/golden_dataset.json`: 30 вопросов по документам, 5 вопросов вне базы и 3 попытки prompt injection.

## Стек

Python 3.11, pytest, DeepEval, Chroma, Ollama (`qwen3.5:4b` для бота, `nomic-embed-text` для эмбеддингов), OpenRouter для модели-судьи, Allure, ruff.

## Запуск (Windows, cmd)

```cmd
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

Заполните в `.env` поля `JUDGE_MODEL` и `OPENROUTER_API_KEY`. Ollama должна быть запущена.

```cmd
.venv\Scripts\python -m pytest -m retrieval
.venv\Scripts\python -m pytest -m llm
.venv\Scripts\python -m pytest --alluredir=allure-results
```

`-m retrieval` запускает быстрые тесты без LLM, `-m llm` запускает медленные тесты с платными запросами к судье.

## Структура

```
docs/      документы банка (markdown)
rag/       chunker, embedder, store, llm, assistant
data/      golden dataset
tests/     тесты
settings.py  настройки из .env
```
