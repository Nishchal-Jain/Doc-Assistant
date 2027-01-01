"""Step 6 & Step 9 — Embedding Generation for Chunks and Questions.

Converts text chunks (Step 6) and user questions (Step 9) into dense vector
representations using an open-source embedding model (SentenceTransformers
'all-MiniLM-L6-v2' by default, or Ollama embeddings).
"""

import threading
from typing import List, Optional
from app.config import settings


class EmbeddingService:
    """Generates dense vector embeddings for documents and user queries."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.provider = (provider or settings.EMBEDDING_PROVIDER).lower()
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self._st_model = None
        self._lock = threading.Lock()

    def _get_st_model(self):
        """Lazy loader for SentenceTransformer model to optimize cold start (offline cache first)."""
        if self._st_model is None:
            with self._lock:
                if self._st_model is None:
                    from sentence_transformers import SentenceTransformer
                    try:
                        # Instant offline load if model is already cached locally (avoids Hub network timeouts)
                        self._st_model = SentenceTransformer(self.model_name, local_files_only=True)
                    except Exception:
                        # Fall back to online download if not yet cached
                        self._st_model = SentenceTransformer(self.model_name)
        return self._st_model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate dense vector embeddings for a list of document chunks (Step 6).

        Args:
            texts: List of chunk text strings.

        Returns:
            List of float vectors, each of dimension matching the embedding model.
        """
        if not texts:
            return []

        if self.provider == "ollama":
            import ollama
            client = ollama.Client(host=settings.OLLAMA_BASE_URL)
            embeddings: List[List[float]] = []
            for text in texts:
                resp = client.embeddings(model=self.model_name, prompt=text)
                embeddings.append(resp["embedding"])
            return embeddings

        # Default: sentence-transformers
        model = self._get_st_model()
        vectors = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> List[float]:
        """Convert a user question into a query vector using the same model (Step 9).

        Args:
            text: Natural language user question string.

        Returns:
            Single float vector representing the query embedding.
        """
        if self.provider == "ollama":
            import ollama
            client = ollama.Client(host=settings.OLLAMA_BASE_URL)
            resp = client.embeddings(model=self.model_name, prompt=text)
            return resp["embedding"]

        # Default: sentence-transformers
        model = self._get_st_model()
        vector = model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        return vector.tolist()


# Global embedding service instance
embedding_service = EmbeddingService()
