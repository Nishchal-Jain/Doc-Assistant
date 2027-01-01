"""Seeding script to ingest the 3 downloaded real Travel Policy PDFs.

Reads PDFs from `data/sample_pdfs/`, processes each through Steps 2 through 7:
- Assigns sequential Document ID (DOC001, DOC002, DOC003)
- Extracts text page by page (Step 3)
- Cleans document text (Step 4)
- Generates chunks with strict metadata (Step 5)
- Computes dense embeddings (Step 6)
- Stores chunks in ChromaDB vector store (Step 7)
- Persists document records in data/documents_registry.json (Step 2)
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.services.chunker import text_chunker
from app.services.document_registry import document_registry
from app.services.embeddings import embedding_service
from app.services.pdf_extractor import pdf_extractor
from app.services.text_cleaner import text_cleaner
from app.services.vector_store import vector_store
from scripts.download_pdfs import download_all_sample_pdfs


def seed_single_document(pdf_path: Path) -> dict:
    """Ingest a single PDF file through the full indexing pipeline."""
    filename = pdf_path.name

    # Check if already registered
    existing_docs = document_registry.list_documents()
    for doc in existing_docs:
        if doc.get("filename") == filename:
            doc_id = doc["document_id"]
            if vector_store.document_exists(doc_id):
                print(f"[SKIP] '{filename}' is already indexed as {doc_id} with {doc['chunk_count']} chunks.")
                return doc

    # Step 2: Generate sequential Document ID
    document_id = document_registry.get_next_document_id()
    print(f"\n[INGESTING] {filename} -> Assigning ID: {document_id}")

    # Copy to uploads directory
    target_upload_path = document_registry.save_local_file(pdf_path, document_id)

    # Step 3: Extract text page by page
    print(f"  Step 3: Extracting pages from {pdf_path.name}...")
    raw_pages = pdf_extractor.extract_pages(target_upload_path)
    page_count = len(raw_pages)
    print(f"  Extracted {page_count} pages.")

    # Step 4: Clean text
    print("  Step 4: Cleaning text and filtering headers/footers...")
    clean_pages = text_cleaner.clean_document_pages(raw_pages)

    # Step 5: Split text into chunks
    print(f"  Step 5: Chunking with size={settings.CHUNK_SIZE}, overlap={settings.CHUNK_OVERLAP}...")
    chunks = text_chunker.chunk_document(
        cleaned_pages=clean_pages,
        document_id=document_id,
        filename=filename,
    )
    chunk_count = len(chunks)
    print(f"  Created {chunk_count} chunks.")

    # Step 6: Generate embeddings
    print(f"  Step 6: Generating embeddings using {settings.EMBEDDING_MODEL}...")
    chunk_texts = [c.text for c in chunks]
    embeddings = embedding_service.embed_documents(chunk_texts)
    print(f"  Generated {len(embeddings)} vector embeddings.")

    # Step 7: Store in ChromaDB
    print(f"  Step 7: Storing {chunk_count} vectors into ChromaDB '{settings.CHROMA_COLLECTION_NAME}'...")
    added = vector_store.add_chunks(chunks=chunks, embeddings=embeddings)
    print(f"  Successfully indexed {added} chunks into vector store.")

    # Step 2: Persist Document Metadata
    record = document_registry.register_document(
        document_id=document_id,
        filename=filename,
        page_count=page_count,
        chunk_count=chunk_count,
        storage_path=str(target_upload_path),
    )
    print(f"[COMPLETE] Registered {document_id} ({filename}) successfully.")
    return record


def seed_all_documents():
    """Download (if needed) and ingest all 3 sample Travel Policy PDFs."""
    print("==================================================================")
    print("Document Q&A Assistant: Seeding Sample Documents")
    print("==================================================================")

    # Ensure PDFs are downloaded
    pdf_paths = download_all_sample_pdfs()

    # Index each document in order
    results = []
    for path in pdf_paths:
        res = seed_single_document(path)
        results.append(res)

    print("\n==================================================================")
    print("Document Indexing Summary:")
    print("==================================================================")
    total_pages = sum(r["page_count"] for r in results)
    total_chunks = sum(r["chunk_count"] for r in results)
    for r in results:
        print(f"  - {r['document_id']}: {r['filename']} ({r['page_count']} pages, {r['chunk_count']} chunks)")
    print(f"Total Documents: {len(results)} | Total Pages: {total_pages} | Total Chunks: {total_chunks}")
    print(f"ChromaDB Total Vectors: {vector_store.get_total_vector_count()}")
    print("==================================================================")


if __name__ == "__main__":
    seed_all_documents()
