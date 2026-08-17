"""
Unified application settings and prompt loader.

Two singletons are exposed:
  settings  — typed env-var configuration (reads .env + environment)
  config    — prompt template loader (reads prompts.yaml)

Import as:
    from src.config.settings import settings, config
"""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Load .env into os.environ so libraries that read os.environ directly
# (LangChain, Tavily, etc.) pick up the values even when running locally.
load_dotenv()

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=".env",
            env_file_encoding="utf-8",
            case_sensitive=True,
        )

        # OpenAI
        OPENAI_API_KEY: str = ""
        # Tavily web search
        TAVILY_API_KEY: str = ""
        # MongoDB
        MONGODB_URL: str = "mongodb://localhost:27017"
        MONGODB_DB_NAME: str = "adaptive_rag"
        # Qdrant
        QDRANT_URL: str = "http://localhost:6333"
        QDRANT_API_KEY: str = ""
        QDRANT_COLLECTION: str = "adaptive_rag_docs"
        # API security (optional shared key)
        API_KEY: str = ""
        # Retrieval
        RETRIEVAL_TOP_K: int = 6
        RETRIEVAL_SCORE_THRESHOLD: float = 0.60
        EMBEDDING_DIMENSION: int = 1536
        # Graph control flow
        MAX_RETRIES: int = 2
        # Chat history
        MAX_HISTORY_MESSAGES: int = 20
        # Document processing
        CHUNK_SIZE: int = 1000
        CHUNK_OVERLAP: int = 150
        # Logging
        LOG_LEVEL: str = "INFO"

except ImportError:
    # Fallback when pydantic-settings is not yet installed.
    # Install it with: pip install pydantic-settings>=2.0.0
    class Settings:  # type: ignore[no-redef]
        OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
        TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")
        MONGODB_URL: str = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
        MONGODB_DB_NAME: str = os.getenv("MONGODB_DB_NAME", "adaptive_rag")
        QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
        QDRANT_API_KEY: str = os.getenv("QDRANT_API_KEY", "")
        QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "adaptive_rag_docs")
        API_KEY: str = os.getenv("API_KEY", "")
        RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "6"))
        RETRIEVAL_SCORE_THRESHOLD: float = float(
            os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.60")
        )
        EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "1536"))
        MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "2"))
        MAX_HISTORY_MESSAGES: int = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))
        CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
        CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
        LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()

# Ensure LangChain/Tavily integrations that read os.environ see the keys.
os.environ.setdefault("OPENAI_API_KEY", settings.OPENAI_API_KEY)
os.environ.setdefault("TAVILY_API_KEY", settings.TAVILY_API_KEY)


class PromptLoader:
    """Loads and caches prompt templates from prompts.yaml."""

    def __init__(self, config_file: str | None = None) -> None:
        base_path = Path(__file__).parent
        path = base_path / "prompts.yaml" if config_file is None else Path(config_file)
        with open(path, "r", encoding="utf-8") as f:
            self._data = yaml.safe_load(f)

    def prompt(self, key: str) -> str:
        """Return the prompt template string identified by key."""
        return self._data["prompts"][key]


# Module-level singleton — use: from src.config.settings import config
config = PromptLoader()
