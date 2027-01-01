"""Step 7 & Step 10 — ChromaDB Vector Store & Top-K Retrieval.

Persists document chunks, dense embeddings, and metadata into a persistent
ChromaDB collection ('document_qa_collection') (Step 7).
Executes vector similarity search with optional document_id filtering (Step 10).
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from app.config import settings
from app.services.chunker import DocumentChunk
from app.services.embeddings import embedding_service


class VectorStoreService:
    """Manages persistent ChromaDB vector indexing and retrieval."""

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        raw_persist_dir = persist_dir or settings.CHROMA_PERSIST_DIR
        # Ensure absolute path resolution relative to BASE_DIR if needed
        p = Path(raw_persist_dir)
        if not p.is_absolute():
            p = settings.BASE_DIR / raw_persist_dir
        self.persist_dir = str(p)
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)

        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME

        # Initialize persistent Chroma client
        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
    ) -> int:
        """Add chunks, dense embeddings, and metadata to ChromaDB (Step 7).

        Args:
            chunks: List of DocumentChunk instances.
            embeddings: Corresponding vector embeddings.

        Returns:
            Number of chunks successfully added.
        """
        if not chunks:
            return 0

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for chunk in chunks:
            chunk_id = str(chunk.metadata["chunk_id"])
            ids.append(chunk_id)
            documents.append(chunk.text)
            # Ensure metadata values are compatible with Chroma (str, int, float, bool)
            clean_meta = {
                "document_id": str(chunk.metadata.get("document_id", "")),
                "filename": str(chunk.metadata.get("filename", "")),
                "page_number": int(chunk.metadata.get("page_number", 1)),
                "chunk_id": chunk_id,
            }
            metadatas.append(clean_meta)

        # ChromaDB batch upsert
        # To avoid hitting batch limits on very large documents, chunk batches of 250
        batch_size = 250
        total_added = 0
        for i in range(0, len(ids), batch_size):
            end_idx = min(i + batch_size, len(ids))
            self.collection.upsert(
                ids=ids[i:end_idx],
                embeddings=embeddings[i:end_idx],
                documents=documents[i:end_idx],
                metadatas=metadatas[i:end_idx],
            )
            total_added += (end_idx - i)

        return total_added

    def query_similar(
        self,
        query_vector: List[float],
        top_k: int = 5,
        document_id: Optional[str] = None,
        query_text: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve the Top-K most relevant chunks using vector similarity and hybrid reranking (Step 10).

        Args:
            query_vector: Vector embedding of the user's question.
            top_k: Number of chunks to retrieve (default: 5).
            document_id: Optional document_id filter (e.g. 'DOC001').
            query_text: Optional natural language question for hybrid keyword & topic re-ranking.

        Returns:
            List of dictionaries containing chunk text, metadata, distance, and similarity scores.
        """
        total_count = self.collection.count()
        if total_count == 0:
            return []

        where_filter = {"document_id": document_id} if document_id else None

        # Detect explicitly named organization so relevant document chunks aren't drowned out by larger PDFs
        target_org: Optional[str] = None
        if query_text and not document_id:
            q_clean = query_text.lower()
            if "trinity" in q_clean:
                target_org = "trinity"
            elif "chapel" in q_clean:
                target_org = "chapel"
            elif "education" in q_clean or "us ed" in q_clean or "u.s. ed" in q_clean:
                target_org = "us_ed"

            # Resolve matching document_id(s) dynamically from Chroma metadata
            if target_org:
                try:
                    sample_metas = self.collection.get(include=["metadatas"])
                    matched_ids = sorted({
                        m["document_id"]
                        for m in (sample_metas.get("metadatas") or [])
                        if m and target_org in str(m.get("filename", "")).lower() and m.get("document_id")
                    })
                    if len(matched_ids) == 1:
                        where_filter = {"document_id": matched_ids[0]}
                    elif len(matched_ids) > 1:
                        where_filter = {"document_id": {"$in": matched_ids}}
                except Exception:
                    pass

        # Fetch candidate pool (up to 35 candidates for hybrid re-ranking if query_text is given)
        fetch_k = min(max(35, top_k * 4), total_count) if query_text else min(top_k, total_count)

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=fetch_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        retrieved: List[Dict[str, Any]] = []
        if not results or not results.get("documents") or not results["documents"][0]:
            return []

        docs = results["documents"][0]
        metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
        dists = results["distances"][0] if results.get("distances") else [0.0] * len(docs)

        # If query_text is provided, apply hybrid topic + organization boosting
        if query_text:
            tokens = [
                w for w in re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", query_text.lower())
                if w not in {
                    "what", "when", "where", "which", "who", "whom", "this", "that", "from", "with",
                    "does", "policy", "the", "how", "many", "tell", "about", "explain", "under", "into", "can", "are", "have"
                }
            ]
            doc_orgs = {"trinity", "chapel", "hill", "education"}
            org_tokens = [w for w in tokens if w in doc_orgs]
            topic_tokens = [w for w in tokens if w not in doc_orgs]
            synonyms = {
                "airfare": ["air", "airline", "flight", "ticket", "fares", "commercial", "coach", "economy", "seat", "upgrade"],
                "flight": ["air", "airline", "airfare", "ticket", "coach", "seat"],
                "upgrade": ["upgrades", "premium", "economy", "seats", "cabin", "business", "first"],
                "upgrades": ["upgrade", "premium", "economy", "seats", "cabin", "business", "first"],
                "seat": ["seats", "premium", "economy", "cabin", "upgrade", "business", "first"],
                "seats": ["seat", "premium", "economy", "cabin", "upgrade", "business", "first"],
                "first-class": ["first", "coach", "economy", "business", "upgrade", "air"],
                "first": ["coach", "economy", "upgrade", "class"],
                "class": ["coach", "economy", "business", "first", "seats", "premium"],
                "cancellation": ["cancel", "refund", "penalty", "penalties", "personal"],
                "gratuity": ["tip", "tips", "gratuities", "taxi", "shuttle", "rideshare"],
                "advance": ["advances", "disbursed", "reconciled"],
                "meal": ["meals", "diem", "food", "breakfast", "lunch", "dinner"],
                "mileage": ["mile", "miles", "vehicle", "pov", "automobile"],
                "authorization": ["authorize", "authorized", "approval", "approve", "request"],
                "baggage": ["bag", "bags", "luggage", "checked"],
                "receipt": ["receipts", "itemized", "substantiation"],
            }

            # Detect targeted organization from natural question
            q_clean = query_text.lower()
            target_org: Optional[str] = None
            if "trinity" in q_clean:
                target_org = "trinity"
            elif "chapel" in q_clean:
                target_org = "chapel"
            elif "education" in q_clean or "us ed" in q_clean:
                target_org = "us_ed"

            candidates: List[Dict[str, Any]] = []
            for doc_text, meta, dist in zip(docs, metas, dists):
                sim = max(0.0, 1.0 - (float(dist) / 2.0))
                d_lower = doc_text.lower()
                fn_lower = meta.get("filename", "").lower()

                boost = 0.0
                # Soft penalty for Table of Contents / index pages so actual policy pages rank higher
                if "table of contents" in d_lower or d_lower.count("...") >= 3:
                    boost -= 0.45

                # Strict organization isolation when question explicitly specifies an entity
                if target_org:
                    if target_org in fn_lower:
                        boost += 3.0
                    else:
                        boost -= 10.0  # Heavy penalty prevents cross-document citation contamination
                elif org_tokens:
                    if any(org in fn_lower for org in org_tokens):
                        boost += 0.50
                    elif any(org in d_lower for org in org_tokens):
                        boost += 0.20

                # Topic match
                if topic_tokens:
                    for t in topic_tokens:
                        if t in d_lower:
                            boost += 0.50
                        elif t in synonyms and any(syn in d_lower for syn in synonyms[t]):
                            boost += 0.35

                score = sim + boost
                candidates.append({
                    "text": doc_text,
                    "metadata": meta,
                    "distance": dist,
                    "similarity_score": round(score, 4),
                })

            candidates.sort(key=lambda x: x["similarity_score"], reverse=True)
            return candidates[:top_k]

        for doc_text, meta, dist in zip(docs, metas, dists):
            retrieved.append({
                "text": doc_text,
                "metadata": meta,
                "distance": dist,
                # For cosine distance, similarity is roughly (1 - distance)
                "similarity_score": round(max(0.0, 1.0 - float(dist)), 4),
            })

        return retrieved[:top_k]

    def get_adjacent_chunks(self, chunks: List[Dict[str, Any]], max_add: int = 3) -> List[Dict[str, Any]]:
        """Pull immediately succeeding chunk(s) when top chunks end mid-sentence so rules aren't cut off."""
        if not chunks:
            return chunks

        existing_ids = {str(c.get("metadata", {}).get("chunk_id", "")) for c in chunks}
        needed_ids: List[Tuple[str, float, float]] = []

        for c in chunks[:4]:
            text = (c.get("text") or "").rstrip()
            if not text or text.endswith((".", "!", "?")):
                continue
            cid = str(c.get("metadata", {}).get("chunk_id", ""))
            m = re.match(r"^(DOC\d+)_P(\d+)_C(\d+)$", cid)
            if not m:
                continue
            doc_id, page_num, chunk_idx = m.group(1), int(m.group(2)), int(m.group(3))
            next_cid = f"{doc_id}_P{page_num}_C{chunk_idx + 1}"
            if next_cid not in existing_ids and all(nid != next_cid for nid, _, _ in needed_ids):
                needed_ids.append((next_cid, float(c.get("distance", 0.35)), float(c.get("similarity_score", 0.5)) * 0.92))
            if len(needed_ids) >= max_add:
                break

        if not needed_ids:
            return chunks

        try:
            fetched = self.collection.get(
                ids=[nid for nid, _, _ in needed_ids],
                include=["documents", "metadatas"],
            )
            f_ids = fetched.get("ids") or []
            f_docs = fetched.get("documents") or []
            f_metas = fetched.get("metadatas") or []

            id_to_scores = {nid: (dist, sim) for nid, dist, sim in needed_ids}
            augmented = list(chunks)
            for fid, fdoc, fmeta in zip(f_ids, f_docs, f_metas):
                if not fdoc or fid in existing_ids:
                    continue
                dist, sim = id_to_scores.get(fid, (0.4, 0.5))
                augmented.append({
                    "text": fdoc,
                    "metadata": dict(fmeta or {}),
                    "distance": dist,
                    "similarity_score": round(sim, 4),
                })
                existing_ids.add(fid)
            return augmented
        except Exception:
            return chunks

    def get_total_vector_count(self) -> int:
        """Return total number of vectors in the collection."""
        try:
            return self.collection.count()
        except Exception:
            return 0

    def document_exists(self, document_id: str) -> bool:
        """Check if any chunks from this document are already indexed."""
        try:
            results = self.collection.get(
                where={"document_id": document_id},
                limit=1,
            )
            return len(results.get("ids", [])) > 0
        except Exception:
            return False

    def delete_document(self, document_id: str) -> None:
        """Delete all chunks belonging to a document from ChromaDB."""
        try:
            self.collection.delete(where={"document_id": document_id})
        except Exception:
            pass


# Global vector store instance
vector_store = VectorStoreService()


class ChromaHybridRetriever(BaseRetriever):
    """LangChain BaseRetriever wrapping ChromaDB cosine similarity + hybrid reranking."""

    top_k: int = Field(default=5)
    document_id: Optional[str] = Field(default=None)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        """Execute dense embedding lookup and return LangChain Documents with similarity metadata."""
        query_vector = embedding_service.embed_query(query)
        raw_chunks = vector_store.query_similar(
            query_vector=query_vector,
            top_k=self.top_k,
            document_id=self.document_id,
            query_text=query,
        )
        raw_chunks = vector_store.get_adjacent_chunks(raw_chunks, max_add=3)
        lc_docs: List[Document] = []
        for chunk in raw_chunks:
            meta = dict(chunk.get("metadata", {}))
            meta["distance"] = chunk.get("distance", 0.0)
            meta["similarity_score"] = chunk.get("similarity_score", 0.0)
            # Compute true cosine similarity (Chroma cosine distance d = 1 - cos_sim)
            raw_dist = float(chunk.get("distance", 1.0))
            meta["raw_cosine_similarity"] = round(max(0.0, 1.0 - raw_dist), 4)
            lc_docs.append(Document(page_content=chunk.get("text", ""), metadata=meta))
        return lc_docs
