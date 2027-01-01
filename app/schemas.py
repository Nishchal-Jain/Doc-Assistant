"""Pydantic Models and Schemas for Document Q&A Assistant.

Covers:
- Step 2: Document Upload Response and Registry Schemas
- Step 8: Question Request Schema
- Step 13: Source Citations and Question Response Schemas
- Step 14: Health & List API Schemas
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    """Schema for document upload confirmation (Step 2 & Step 14)."""

    message: str = Field(default="Document uploaded successfully", description="Status message")
    document_id: str = Field(..., description="Unique sequential document ID (e.g. DOC001)")
    filename: str = Field(..., description="Original filename of the uploaded PDF")
    display_text: Optional[str] = Field(
        default=None,
        description="Formatted human-readable confirmation text",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "Document uploaded successfully",
                "document_id": "DOC001",
                "filename": "trinity_travel_policy.pdf",
                "display_text": "Document uploaded successfully\nDocument ID: DOC001",
            }
        }
    }


class DocumentRegistryItem(BaseModel):
    """Metadata representation for an ingested PDF document (Step 2)."""

    document_id: str
    filename: str
    upload_timestamp: str
    page_count: int
    chunk_count: int


class DocumentsListResponse(BaseModel):
    """Response containing all ingested documents in the registry (Step 14)."""

    total: int
    documents: List[DocumentRegistryItem]


class ChatMessage(BaseModel):
    """Single message turn in conversation history."""

    role: str = Field(..., description="Role of the sender: 'user' or 'assistant'")
    content: str = Field(..., description="Message text content")


class QuestionRequest(BaseModel):
    """Schema for querying documents (Step 8 & Step 14)."""

    question: str = Field(
        ...,
        min_length=1,
        description="Natural language question or conversational message",
        examples=["What is the cancellation policy?"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of most relevant context chunks to retrieve",
        examples=[5],
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional document_id filter (e.g. DOC001) to constrain search",
        examples=["DOC001"],
    )
    history: Optional[List[ChatMessage]] = Field(
        default=None,
        description="Conversation history turns for multi-turn context awareness",
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session ID for conversation tracking",
    )


class SourceCitation(BaseModel):
    """Deduplicated citation referencing source document and page (Step 13)."""

    document: str = Field(..., description="Filename of the cited document", examples=["trinity_travel_policy.pdf"])
    page: int = Field(..., description="1-indexed page number of the cited content", examples=[4])


class EvaluationMetrics(BaseModel):
    """Refined real-time RAG evaluation metrics for every generated answer (Step 15)."""

    context_relevance: float = Field(
        ...,
        description="Relevance of retrieved chunks to the question via vector similarity & concept overlap (0.0 - 1.0)",
        examples=[0.96],
    )
    groundedness: float = Field(
        ...,
        description="Sentence-level factual support in retrieved chunks (0.0 - 1.0)",
        examples=[1.0],
    )
    citation_accuracy: float = Field(
        ...,
        description="Precision of cited pages against contributing chunks & refusal rules (0.0 - 1.0)",
        examples=[1.0],
    )
    completeness: float = Field(
        default=1.0,
        description="Coverage of all user question sub-intents and constraints (0.0 - 1.0)",
        examples=[1.0],
    )
    faithfulness: float = Field(
        default=1.0,
        description="Strict numerical, entity, and semantic entailment fidelity without hallucination (0.0 - 1.0)",
        examples=[1.0],
    )
    composite_score: float = Field(
        ...,
        description="Weighted composite RAG quality score (0.0 - 1.0)",
        examples=[0.98],
    )
    verdict: str = Field(
        default="Pass",
        description="Evaluation verdict: High Confidence, Pass, Needs Review, Out-of-Domain Refusal, or Scope Conflict",
        examples=["High Confidence"],
    )
    evaluation_notes: Optional[str] = Field(
        default=None,
        description="Short diagnostic summary explaining the automated evaluation score for this generation",
    )


class QuestionResponse(BaseModel):
    """Exact required output schema for question answering (Step 13 & Step 14)."""

    answer: str = Field(
        ...,
        description="Grounded answer synthesized strictly from retrieved context chunks",
        examples=["The cancellation fee is applicable when..."],
    )
    sources: List[SourceCitation] = Field(
        default_factory=list,
        description="List of document and page citations. Empty if information was unavailable.",
    )
    evaluation: Optional[EvaluationMetrics] = Field(
        default=None,
        description="Real-time RAG evaluation metrics (groundedness, faithfulness, relevance, citation accuracy, completeness)",
    )
    follow_up_questions: List[str] = Field(
        default_factory=list,
        description="Three contextual follow-up questions based on the answer and retrieved chunks",
        examples=[
            [
                "What documentation is required to claim airfare reimbursement?",
                "Are there any exceptions for first or business class airfare?",
                "How many days in advance must flights be booked?",
            ]
        ],
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Conversation session ID",
    )
    message_id: Optional[str] = Field(
        default=None,
        description="Unique ID of this assistant response message for feedback & tracking",
    )
    standalone_question: Optional[str] = Field(
        default=None,
        description="Context-resolved standalone query used for retrieval when conversation history was applied",
    )
    response_type: str = Field(
        default="answer",
        description="Classification of response: 'answer', 'not_found', 'conversational', or 'scope_conflict'",
    )
    improved: bool = Field(
        default=False,
        description="True when regenerated via Dislike -> Auto-Improve feedback loop",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "answer": "The cancellation fee is applicable...",
                "sources": [{"document": "travel_policy.pdf", "page": 4}],
                "evaluation": {
                    "context_relevance": 0.96,
                    "groundedness": 1.0,
                    "citation_accuracy": 1.0,
                    "completeness": 1.0,
                    "faithfulness": 1.0,
                    "composite_score": 0.98,
                    "verdict": "High Confidence",
                },
            }
        }
    }


class FeedbackRequest(BaseModel):
    """Schema for user thumbs-up / thumbs-down ratings on generated answers."""

    question: str = Field(..., description="User's original question")
    answer: str = Field(..., description="Assistant's generated answer")
    rating: str = Field(..., description="'like' or 'dislike'")
    message_id: Optional[str] = Field(default=None, description="Unique message identifier")
    document_id: Optional[str] = Field(default=None, description="Active document scope ID if any")
    session_id: Optional[str] = Field(default=None, description="Conversation session ID")
    comment: Optional[str] = Field(default=None, description="Optional user comment")


class ImproveAnswerRequest(BaseModel):
    """Schema for regenerating an improved answer after user Dislike / critique."""

    question: str = Field(..., min_length=1, description="User's original question")
    previous_answer: str = Field(..., description="Previously generated answer that user disliked")
    reason: Optional[str] = Field(
        default="Make the answer more complete, accurate, and clearly cited",
        description="Dislike reason or user instruction for improving the answer",
    )
    top_k: int = Field(default=8, ge=1, le=20, description="Expanded retrieval depth for improvement pass")
    document_id: Optional[str] = Field(default=None, description="Active document scope ID if any")
    session_id: Optional[str] = Field(default=None, description="Conversation session ID")
    message_id: Optional[str] = Field(default=None, description="Message ID of the turn being improved")


class FeedbackStatsResponse(BaseModel):
    """Aggregated user satisfaction metrics."""

    total_feedback: int
    likes: int
    dislikes: int
    satisfaction_rate: float
    message: str = "Feedback retrieved successfully"


class ConversationTurn(BaseModel):
    """Single persisted Q&A turn in a conversation session."""

    message_id: str
    timestamp: str
    question: str
    standalone_question: Optional[str] = None
    answer: str
    sources: List[SourceCitation] = Field(default_factory=list)
    evaluation: Optional[EvaluationMetrics] = None
    follow_up_questions: List[str] = Field(default_factory=list)
    document_id: Optional[str] = None
    feedback: Optional[str] = None
    feedback_comment: Optional[str] = None
    elapsed_ms: Optional[int] = None
    response_type: str = "answer"
    improved: bool = False


class ConversationSummary(BaseModel):
    """Summary metadata for a saved conversation session."""

    session_id: str
    title: str
    created_at: str
    updated_at: str
    turn_count: int
    document_id: Optional[str] = None
    last_question: Optional[str] = None


class ConversationsListResponse(BaseModel):
    """Response listing saved conversation sessions."""

    total: int
    conversations: List[ConversationSummary]


class ConversationDetailResponse(BaseModel):
    """Full detail and turn history of a single conversation session."""

    session_id: str
    title: str
    created_at: str
    updated_at: str
    document_id: Optional[str] = None
    turns: List[ConversationTurn] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Health check response schema (Step 14)."""

    status: str = Field(default="ok", examples=["healthy"])
    chroma_vectors: int = Field(..., description="Total number of indexed vectors in ChromaDB", examples=[142])
    ollama_connected: bool = Field(..., description="Whether Ollama LLM endpoint is reachable", examples=[True])
    cloud_configured: bool = Field(default=False, description="Whether an OpenAI-compatible Cloud LLM API key is active")
    llm_provider: str = Field(default="deterministic-fallback", description="Active inference backend")
    active_model: str = Field(..., description="Configured active LLM model", examples=["llama3"])
    embedding_model: str = Field(..., description="Configured active embedding model", examples=["all-MiniLM-L6-v2"])
    orchestrator: str = Field(default="LangGraph StateGraph + LangChain LCEL", description="RAG orchestration framework")
    message: Optional[str] = None
