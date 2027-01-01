"""Step 14 — FastAPI Application Endpoints.

Exposes the production-grade Document Q&A Assistant API:
- POST /documents/upload — Upload, extract, clean, chunk, embed, and index a PDF (Steps 2–7)
- POST /ask — Query the indexed documents using RAG (Steps 8–13)
- GET /documents — List all indexed documents from the registry
- GET /health — Comprehensive health check including ChromaDB and Ollama status
"""

from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.schemas import (
    ConversationDetailResponse,
    ConversationsListResponse,
    DocumentRegistryItem,
    DocumentsListResponse,
    DocumentUploadResponse,
    FeedbackRequest,
    FeedbackStatsResponse,
    HealthResponse,
    ImproveAnswerRequest,
    QuestionRequest,
    QuestionResponse,
)
from app.services.chunker import text_chunker
from app.services.conversation_store import conversation_store
from app.services.document_registry import document_registry
from app.services.embeddings import embedding_service
from app.services.feedback_store import feedback_store
from app.services.graph_rag import langgraph_rag
from app.services.pdf_extractor import pdf_extractor
from app.services.rag_engine import rag_engine
from app.services.text_cleaner import text_cleaner
from app.services.vector_store import vector_store

# Initialize FastAPI application with rich OpenAPI documentation metadata
app = FastAPI(
    title="Document Q&A Assistant API (GenAI + RAG)",
    description=(
        "Production-grade Document Q&A Assistant built with FastAPI, PyMuPDF, "
        "LangChain Recursive Chunker, SentenceTransformers/Ollama Embeddings, "
        "ChromaDB Vector Store, and Ollama LLM.\n\n"
        "Explicitly implements Steps 1 through 15 of the specification pipeline:\n"
        "PDF -> Text Extraction -> Cleaning -> Chunking -> Embeddings -> Vector Store -> "
        "Query -> Retrieval -> Prompt Construction -> LLM Inference -> Grounded Answer + Citations."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for frontend and testing integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static assets directory
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", tags=["Frontend"])
async def serve_frontend():
    """Serves the Document Q&A Assistant web frontend."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {
        "service": "Document Q&A Assistant API",
        "status": "online",
        "docs_url": "/docs",
        "health_url": "/health",
    }


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Silences browser favicon requests with 204 No Content."""
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/api", tags=["General"])
async def api_info():
    """API metadata and endpoints information."""
    return {
        "service": "Document Q&A Assistant API",
        "status": "online",
        "docs_url": "/docs",
        "health_url": "/health",
        "endpoints": {
            "upload_pdf": "POST /documents/upload",
            "ask_question": "POST /ask",
            "list_documents": "GET /documents",
            "health_check": "GET /health",
        },
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="System Health & Component Status",
    tags=["Monitoring"],
)
async def health_check():
    """Health check reporting API status, ChromaDB vectors, and active LLM provider."""
    ollama_ok = rag_engine.is_ollama_alive()
    cloud_ok = bool(settings.OPENAI_API_KEY)
    total_vectors = vector_store.get_total_vector_count()

    if cloud_ok:
        base = (settings.OPENAI_API_BASE or "").lower()
        provider = "Groq Cloud" if "groq" in base else ("xAI Grok" if "x.ai" in base else "OpenAI-Compatible Cloud")
        health_status = "healthy"
        msg = f"Operational via {provider} ({settings.LLM_MODEL}) + LangGraph"
    elif ollama_ok:
        provider = "Ollama Local"
        health_status = "healthy"
        msg = f"Operational via Ollama ({settings.LLM_MODEL}) + LangGraph"
    else:
        provider = "Grounded Extractive Engine"
        health_status = "degraded"
        msg = "Cloud API unconfigured & Ollama offline. Grounded deterministic engine + LangGraph active."

    return HealthResponse(
        status=health_status,
        chroma_vectors=total_vectors,
        ollama_connected=ollama_ok,
        cloud_configured=cloud_ok,
        llm_provider=provider,
        active_model=settings.LLM_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
        orchestrator="LangGraph StateGraph + LangChain LCEL",
        message=msg,
    )


@app.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload & Index a PDF Document (Steps 2–7)",
    tags=["Documents"],
)
async def upload_document(file: UploadFile = File(...)):
    """Accepts a PDF file, runs Steps 2 through 7, and returns the confirmation + document_id.

    - Step 2: Generates sequential ID (DOC001, DOC002) and saves PDF to data/uploads/
    - Step 3: Extracts raw text page by page with PyMuPDF
    - Step 4: Cleans text (removes extra spaces, blank lines, control chars, repeated headers/footers)
    - Step 5: Splits text into recursive chunks with strict metadata
    - Step 6: Generates dense vector embeddings
    - Step 7: Stores chunks, embeddings, and metadata into persistent ChromaDB
    - Persists document metadata into documents_registry.json
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file format. Only PDF files (.pdf) are accepted.",
        )

    # Step 2: Generate sequential Document ID
    document_id = document_registry.get_next_document_id()
    filename = file.filename

    # Save uploaded file
    saved_path = document_registry.save_uploaded_file(file, document_id)

    try:
        # Step 3: Extract Text Page by Page
        raw_pages = pdf_extractor.extract_pages(saved_path)
        page_count = len(raw_pages)
        if page_count == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The uploaded PDF contains no readable pages.",
            )

        # Step 4: Clean the Text
        clean_pages = text_cleaner.clean_document_pages(raw_pages)

        # Step 5: Split Text into Chunks
        chunks = text_chunker.chunk_document(
            cleaned_pages=clean_pages,
            document_id=document_id,
            filename=filename,
        )
        chunk_count = len(chunks)

        if chunk_count == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No extractable text content found to index after cleaning.",
            )

        # Step 6: Generate Embeddings
        chunk_texts = [c.text for c in chunks]
        embeddings = embedding_service.embed_documents(chunk_texts)

        # Step 7: Store in ChromaDB
        vector_store.add_chunks(chunks=chunks, embeddings=embeddings)

        # Step 2: Persist Document Metadata in Registry
        document_registry.register_document(
            document_id=document_id,
            filename=filename,
            page_count=page_count,
            chunk_count=chunk_count,
            storage_path=str(saved_path),
        )

        display_text = (
            f"Document uploaded successfully\n"
            f"Document ID: {document_id}\n"
            f"Filename: {filename}\n"
            f"Pages: {page_count}\n"
            f"Chunks Indexed: {chunk_count}"
        )

        return DocumentUploadResponse(
            message="Document uploaded successfully",
            document_id=document_id,
            filename=filename,
            display_text=display_text,
        )

    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing and indexing document: {str(err)}",
        )


@app.get(
    "/documents",
    response_model=DocumentsListResponse,
    summary="List All Ingested Documents",
    tags=["Documents"],
)
async def list_documents():
    """Returns all uploaded documents from the registry with page count and chunk count."""
    records = document_registry.list_documents()
    items = [DocumentRegistryItem(**r) for r in records]
    return DocumentsListResponse(total=len(items), documents=items)


@app.delete(
    "/documents/{document_id}",
    summary="Delete Ingested Document",
    tags=["Documents"],
)
async def delete_document(document_id: str):
    """Deletes a document from the registry, removes all its vector chunks from ChromaDB, and deletes the file."""
    doc = document_registry.get_document(document_id)
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )

    # 1. Delete all chunks belonging to this document from ChromaDB
    try:
        vector_store.delete_document(document_id)
    except Exception as err:
        pass

    # 2. Remove document record from registry and disk
    deleted = document_registry.delete_document(document_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete document from registry.",
        )

    return {
        "status": "success",
        "message": f"Document '{document_id}' and all associated vectors deleted successfully.",
        "document_id": document_id,
        "filename": doc.get("filename"),
    }


def _resolve_pdf_path_by_filename(filename: str) -> Optional[Path]:
    """Shared helper to resolve an indexed or local PDF file path by original filename."""
    records = document_registry.list_documents()
    for r in records:
        if r.get("filename") == filename or r.get("filename", "").lower() == filename.lower():
            p = Path(r.get("storage_path", ""))
            if p.exists():
                return p

    alt_paths = list(settings.UPLOADS_DIR.glob(f"*_{filename}")) + [
        settings.UPLOADS_DIR / filename,
        settings.SAMPLE_PDFS_DIR / filename,
    ]
    for p in alt_paths:
        if p.exists():
            return p
    return None


@app.get(
    "/documents/{document_id}/pdf",
    summary="View PDF Document by ID",
    tags=["Documents"],
)
async def view_document_pdf(document_id: str):
    """Serves the PDF file inline for in-browser viewing and citation page navigation."""
    doc = document_registry.get_document(document_id)
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    storage_path = Path(doc.get("storage_path", ""))
    if not storage_path.exists():
        alt_paths = [
            settings.UPLOADS_DIR / f"{document_id}_{doc.get('filename')}",
            settings.UPLOADS_DIR / doc.get("filename", ""),
            settings.SAMPLE_PDFS_DIR / doc.get("filename", ""),
        ]
        for p in alt_paths:
            if p.exists():
                storage_path = p
                break

    if not storage_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"PDF file for '{document_id}' does not exist on disk.",
        )

    return FileResponse(
        path=str(storage_path),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{doc.get("filename", "document.pdf")}"'},
    )


@app.get(
    "/documents/file/{filename}",
    summary="View PDF Document by Filename",
    tags=["Documents"],
)
async def view_document_by_filename(filename: str):
    """Serves a PDF document by its original filename inline for direct page citation links."""
    target_path = _resolve_pdf_path_by_filename(filename)
    if not target_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File '{filename}' not found.",
        )

    return FileResponse(
        path=str(target_path),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@app.get(
    "/documents/file/{filename}/page/{page_number}/image",
    summary="Render Exact PDF Page as High-Resolution Image",
    tags=["Documents"],
)
async def render_pdf_page_image(filename: str, page_number: int):
    """Renders the exact requested 1-indexed page of a PDF as a high-resolution PNG image."""
    target_path = _resolve_pdf_path_by_filename(filename)
    if not target_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File '{filename}' not found.",
        )

    try:
        import pymupdf
        doc = pymupdf.open(str(target_path))
        total_pages = len(doc)
        if page_number < 1 or page_number > total_pages:
            doc.close()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Page {page_number} out of range (1-{total_pages}).",
            )
        page = doc.load_page(page_number - 1)
        pix = page.get_pixmap(dpi=150)
        img_bytes = pix.tobytes("png")
        doc.close()

        return Response(
            content=img_bytes,
            media_type="image/png",
            headers={
                "X-Total-Pages": str(total_pages),
                "X-Current-Page": str(page_number),
                "Cache-Control": "public, max-age=3600",
            },
        )
    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to render page image: {str(err)}",
        )


@app.post(
    "/ask",
    response_model=QuestionResponse,
    summary="Ask Question via LangGraph RAG (Steps 8–13)",
    tags=["Q&A Assistant"],
)
async def ask_question(request: QuestionRequest):
    """Executes the stateful LangGraph RAG pipeline for a user question:

    - Step 8: Accepts question, top_k, optional history, and optional document_id filter
    - Step 9: Converts question into an embedding vector with multi-turn context
    - Step 10: Retrieves top_k relevant chunks from ChromaDB with scope verification
    - Step 11: Constructs grounded RAG prompt with conversation history and anti-hallucination rules
    - Step 12: Dispatches prompt to LLM (Groq / Ollama / deterministic fallback)
    - Step 13: Formats answer, generates 3 follow-ups, and returns deduplicated citations
    - Step 15: Computes real-time multi-dimensional evaluation metrics for all generations
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question string cannot be empty.",
        )

    # Check if vector store has any indexed data
    if vector_store.get_total_vector_count() == 0:
        return QuestionResponse(
            answer="No documents have been uploaded or indexed yet. Please upload a PDF document first.",
            sources=[],
        )

    try:
        response = langgraph_rag.run(
            question=question,
            document_id=request.document_id,
            top_k=request.top_k,
            history=request.history,
            session_id=request.session_id,
        )
        return response
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating answer: {str(err)}",
        )


@app.post(
    "/ask/improve",
    response_model=QuestionResponse,
    summary="Improve / Re-Answer Disliked Response with Deeper Grounded Retrieval",
    tags=["Q&A Assistant"],
)
async def improve_disliked_answer(request: ImproveAnswerRequest):
    """Regenerates a sharper, deeper, citation-verified answer when a user clicks Dislike -> Improve."""
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question string cannot be empty.",
        )

    if vector_store.get_total_vector_count() == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No documents are indexed yet.",
        )

    try:
        return langgraph_rag.improve_answer(
            question=question,
            previous_answer=request.previous_answer,
            reason=request.reason,
            document_id=request.document_id,
            top_k=request.top_k,
            session_id=request.session_id,
            message_id=request.message_id,
        )
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error improving answer: {str(err)}",
        )


@app.post(
    "/feedback",
    response_model=FeedbackStatsResponse,
    summary="Record or Update User Feedback (Like / Dislike)",
    tags=["Feedback"],
)
async def submit_feedback(request: FeedbackRequest):
    """Records or toggles user thumbs-up (like) or thumbs-down (dislike) on an answer."""
    if request.rating.lower() not in ["like", "dislike"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Rating must be either 'like' or 'dislike'.",
        )
    stats = feedback_store.record_feedback(
        question=request.question,
        answer=request.answer,
        rating=request.rating,
        message_id=request.message_id,
        document_id=request.document_id,
        comment=request.comment,
        session_id=request.session_id,
    )
    conversation_store.update_turn_feedback(
        session_id=request.session_id,
        message_id=request.message_id,
        rating=request.rating,
        comment=request.comment,
    )
    return FeedbackStatsResponse(
        total_feedback=stats["total_feedback"],
        likes=stats["likes"],
        dislikes=stats["dislikes"],
        satisfaction_rate=stats["satisfaction_rate"],
        message=f"Feedback '{request.rating}' recorded successfully",
    )


@app.get(
    "/feedback/stats",
    response_model=FeedbackStatsResponse,
    summary="Get User Satisfaction Statistics",
    tags=["Feedback"],
)
async def get_feedback_stats():
    """Returns aggregated like/dislike counts and satisfaction percentage."""
    stats = feedback_store.get_stats()
    return FeedbackStatsResponse(
        total_feedback=stats["total_feedback"],
        likes=stats["likes"],
        dislikes=stats["dislikes"],
        satisfaction_rate=stats["satisfaction_rate"],
        message="Feedback stats retrieved successfully",
    )


@app.get(
    "/conversations",
    response_model=ConversationsListResponse,
    summary="List Saved Conversation History Sessions",
    tags=["Conversation History"],
)
async def list_conversations():
    """Returns all saved conversation sessions ordered by most recently updated."""
    sessions = conversation_store.list_sessions()
    return ConversationsListResponse(total=len(sessions), conversations=sessions)


@app.get(
    "/conversations/{session_id}",
    response_model=ConversationDetailResponse,
    summary="Get Full Conversation History",
    tags=["Conversation History"],
)
async def get_conversation_detail(session_id: str):
    """Returns complete turn history, evaluations, sources, and follow-ups for a session."""
    session = conversation_store.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation session '{session_id}' not found.",
        )
    return session


@app.delete(
    "/conversations/{session_id}",
    summary="Delete Conversation History Session",
    tags=["Conversation History"],
)
async def delete_conversation(session_id: str):
    """Deletes a persisted conversation history session."""
    deleted = conversation_store.delete_session(session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation session '{session_id}' not found.",
        )
    return {"status": "success", "message": f"Conversation '{session_id}' deleted.", "session_id": session_id}


@app.get(
    "/graph/architecture",
    summary="Inspect Live LangGraph StateGraph Topology",
    tags=["Monitoring"],
)
async def get_graph_architecture():
    """Returns the compiled LangGraph workflow nodes, conditional edges, and Mermaid diagram."""
    return {
        "orchestrator": "LangGraph StateGraph + LangChain LCEL",
        "checkpointer": "MemorySaver (thread-scoped conversation memory)",
        "mermaid": langgraph_rag.get_graph_mermaid(),
    }


if __name__ == "__main__":
    import os
    import uvicorn

    enable_reload = os.getenv("UVICORN_RELOAD", "false").lower() == "true"
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=enable_reload)
