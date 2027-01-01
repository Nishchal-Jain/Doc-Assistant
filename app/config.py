"""Step 1 — Configuration & Environment Settings.

Defines the centralized application settings using Pydantic Settings,
managing paths, Ollama LLM, Embedding models, ChromaDB, and Chunking parameters.
"""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

# Prevent HuggingFace tokenizers multiprocessing semaphore leaks on macOS shutdown
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class Settings(BaseSettings):
    """Centralized configuration for the Document Q&A Assistant."""

    # Project Root and Data Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOADS_DIR: Path = BASE_DIR / "data" / "uploads"
    SAMPLE_PDFS_DIR: Path = BASE_DIR / "data" / "sample_pdfs"
    REGISTRY_PATH: Path = BASE_DIR / "data" / "documents_registry.json"

    # Step 1: Open-source LLM via Ollama + Optional OpenAI-compatible fallback
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "llama3"
    LLM_TEMPERATURE: float = 0.0
    OPENAI_API_BASE: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None

    # Step 1 & Step 6: Open-source Embedding Model
    # Provider: 'sentence-transformers' or 'ollama'
    EMBEDDING_PROVIDER: str = "sentence-transformers"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Step 1 & Step 7: Vector Store path & collection
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    CHROMA_COLLECTION_NAME: str = "document_qa_collection"

    # Step 1 & Step 5: Chunking parameters
    CHUNK_SIZE: int = 600
    CHUNK_OVERLAP: int = 120

    # Step 14: Server API settings
    HOST: str = "0.0.0.0"
    PORT: int = 8005

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        self.SAMPLE_PDFS_DIR.mkdir(parents=True, exist_ok=True)
        chroma_path = Path(self.CHROMA_PERSIST_DIR)
        if not chroma_path.is_absolute():
            chroma_path = self.BASE_DIR / self.CHROMA_PERSIST_DIR
        chroma_path.mkdir(parents=True, exist_ok=True)


# Instantiate singleton settings
settings = Settings()
settings.ensure_directories()
