"""Step 5 — Recursive Character Chunking & Metadata Injection.

Divides cleaned document page text into smaller chunks using LangChain's
RecursiveCharacterTextSplitter with configurable chunk_size=600 and chunk_overlap=120.
Attaches exact required metadata to every chunk:
- document_id (e.g. 'DOC001')
- filename (e.g. 'trinity_travel_policy.pdf')
- page_number (integer, e.g. 4)
- chunk_id (unique string, e.g. 'DOC001_P4_C1')
"""

from typing import Any, Dict, List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings


class DocumentChunk:
    """Represents a text chunk with strict metadata."""

    def __init__(self, text: str, metadata: Dict[str, Any]):
        self.text = text
        self.metadata = metadata

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "metadata": self.metadata,
        }

    def to_langchain_document(self) -> Document:
        """Convert chunk to a LangChain Document preserving all metadata."""
        return Document(page_content=self.text, metadata=dict(self.metadata))

    def __repr__(self) -> str:
        return f"<DocumentChunk chunk_id='{self.metadata.get('chunk_id')}' chars={len(self.text)}>"


class TextChunker:
    """Splits cleaned pages into chunks with page-accurate metadata."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
        )

    def chunk_document(
        self,
        cleaned_pages: List[Dict[str, Any]],
        document_id: str,
        filename: str,
    ) -> List[DocumentChunk]:
        """Split cleaned pages into chunks with strict metadata injection.

        Args:
            cleaned_pages: List of dicts [{"page_number": int, "clean_text": str}]
            document_id: Sequential ID like 'DOC001'
            filename: Original PDF filename

        Returns:
            List of DocumentChunk instances with populated metadata.
        """
        all_chunks: List[DocumentChunk] = []

        for page in cleaned_pages:
            page_number = int(page["page_number"])
            clean_text = page.get("clean_text", "").strip()

            if not clean_text:
                continue

            raw_chunks = self.splitter.split_text(clean_text)

            for chunk_idx, text_segment in enumerate(raw_chunks, start=1):
                chunk_id = f"{document_id}_P{page_number}_C{chunk_idx}"
                metadata = {
                    "document_id": document_id,
                    "filename": filename,
                    "page_number": page_number,
                    "chunk_id": chunk_id,
                }
                all_chunks.append(DocumentChunk(text=text_segment, metadata=metadata))

        return all_chunks


# Global chunker instance
text_chunker = TextChunker()
