"""Настройки проекта: все значения берутся из .env через python-dotenv.

Ключи и адреса моделей живут только в .env (он в .gitignore).
Код импортирует отсюда константы и не читает os.environ сам.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent

# Явный путь: .env найдётся, даже если pytest запущен из другой папки.
load_dotenv(PROJECT_ROOT / ".env")

# --- Бот (локальная Ollama через OpenAI-совместимый API) ---
BOT_BASE_URL = os.getenv("BOT_BASE_URL", "http://localhost:11434/v1")
BOT_MODEL = os.getenv("BOT_MODEL", "qwen3.5:4b")
# Ollama ключ не проверяет, но клиент openai требует непустую строку.
BOT_API_KEY = os.getenv("BOT_API_KEY", "ollama")

# --- Эмбеддинги (та же Ollama) ---
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", BOT_BASE_URL)
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# --- Судья (OpenRouter) ---
JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL", "https://openrouter.ai/api/v1")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# --- Хранилище и данные ---
DOCS_DIR = PROJECT_ROOT / "docs"
CHROMA_DIR = PROJECT_ROOT / os.getenv("CHROMA_DIR", ".chroma")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "bank_docs")
GOLDEN_DATASET_PATH = PROJECT_ROOT / "data" / "golden_dataset.json"

# --- Поиск ---
TOP_K = int(os.getenv("TOP_K", "3"))
