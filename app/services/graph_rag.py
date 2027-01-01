"""LangChain + LangGraph Adaptive Stateful RAG Orchestrator.

Properly combines:
1. LangChain Core Primitives:
   - `ChromaHybridRetriever(BaseRetriever)` returning `langchain_core.documents.Document`
   - `GroundedPolicyChatModel(BaseChatModel)` supporting Cloud APIs, Ollama, and grounded fallback
   - `ChatPromptTemplate`, `MessagesPlaceholder`, `HumanMessage`, `AIMessage`, `StrOutputParser`
   - LCEL chains (`prompt | chat_model | StrOutputParser()`)
2. LangGraph Adaptive Workflow (`StateGraph` + `MemorySaver` Checkpointer):
   - Thread-scoped stateful memory (`thread_id = session_id`) synced with persistent `ConversationStore`
   - Adaptive routing (`add_conditional_edges`):
     * Conversational greetings / assistant identity / document inventory -> `handle_conversational` (natural LLM tone, zero hallucinated facts, no fake citations or follow-ups)
     * Scope mismatch -> `handle_conflict`
     * Document Q&A -> `retrieve` -> `grade_documents` -> (`handle_empty` OR `generate`) -> `evaluate` -> (`suggest_followups` ONLY when answered from documents, else `END`)
"""

import re
import time
import uuid
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.schemas import ChatMessage, EvaluationMetrics, QuestionResponse, SourceCitation
from app.services.conversation_store import conversation_store
from app.services.document_registry import document_registry
from app.services.evaluator import real_time_evaluator
from app.services.feedback_store import feedback_store
from app.services.lc_models import GroundedPolicyChatModel
from app.services.rag_engine import rag_engine
from app.services.vector_store import ChromaHybridRetriever


class RAGGraphState(TypedDict, total=False):
    """Typed state passed across LangGraph nodes and persisted in MemorySaver checkpoints."""

    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    standalone_question: str
    history_dicts: List[Dict[str, str]]
    document_id: Optional[str]
    target_filename: Optional[str]
    top_k: int
    session_id: Optional[str]

    # Routing / Guardrail flags
    conversational_intent: Optional[str]
    scope_conflict_answer: Optional[str]
    response_type: str  # 'answer', 'not_found', 'conversational', 'scope_conflict'

    # Retrieval outputs
    retrieved_docs: List[Document]
    retrieved_chunks: List[Dict[str, Any]]
    context_text: str

    # Generation outputs
    answer: str
    sources: List[SourceCitation]

    # Evaluation & Follow-up outputs
    evaluation: EvaluationMetrics
    follow_up_questions: List[str]


def _classify_conversational_intent(question: str) -> Optional[str]:
    """Detect pure greetings, thanks, assistant capability questions, or document inventory queries.

    Crucially returns None whenever a domain/factual question is present so RAG always runs.
    """
    q_clean = re.sub(r"[!?.,]+$", "", question.strip().lower()).strip()
    if not q_clean:
        return "greeting"

    # Never shortcut if there's an explicit policy/factual query embedded
    factual_signals = [
        "policy", "policies", "airfare", "flight", "hotel", "lodging", "meal", "per diem",
        "mileage", "gratuity", "tip", "advance", "cancel", "reimburs", "authorization",
        "receipt", "baggage", "car", "rental", "alcohol", "compensatory", "trinity",
        "chapel", "education", "radius", "approve", "submit", "fee", "cost", "rate",
        "mars", "world cup", "bitcoin", "crypto", "pet", "submarine", "cookie", "recipe",
    ]
    if any(re.search(rf"\b{re.escape(sig)}", q_clean) for sig in factual_signals):
        return None

    greeting_patterns = [
        r"^(hi|hello|hey|hiya|greetings|yo|sup|howdy)(\s+(there|assistant|ai|docassist|bot))?$",
        r"^good\s+(morning|afternoon|evening|day)(\s+.*)?$",
        r"^how\s+are\s+you(\s+doing)?$",
        r"^how('?s|\s+is)\s+it\s+going$",
    ]
    if any(re.match(p, q_clean) for p in greeting_patterns):
        return "greeting"

    thanks_patterns = [
        r"^(thanks|thank\s+you|thx|ty|appreciated|much\s+appreciated|great\s+thanks|ok\s+thanks)(\s+.*)?$",
        r"^(bye|goodbye|see\s+you|take\s+care)$",
    ]
    if any(re.match(p, q_clean) for p in thanks_patterns):
        return "thanks"

    identity_patterns = [
        r"^(who|what)\s+are\s+you$",
        r"^what\s+can\s+you\s+do$",
        r"^how\s+(do|can)\s+you\s+help(\s+me)?$",
        r"^help(\s+me)?$",
    ]
    if any(re.match(p, q_clean) for p in identity_patterns):
        return "identity"

    inventory_patterns = [
        r"^(what|which)\s+(documents?|files?|pdfs?)\s+(are\s+)?(uploaded|indexed|available|in\s+the\s+system|do\s+you\s+have)$",
        r"^list\s+(all\s+)?(documents?|files?|pdfs?)$",
    ]
    if any(re.match(p, q_clean) for p in inventory_patterns):
        return "inventory"

    return None


def _docs_to_chunk_dicts(docs: List[Document]) -> List[Dict[str, Any]]:
    """Bridge LangChain Document objects to structured chunk dicts for evaluator & citation utilities."""
    return [
        {
            "text": d.page_content,
            "metadata": dict(d.metadata),
            "distance": d.metadata.get("distance", 0.0),
            "similarity_score": d.metadata.get("similarity_score", 0.0),
        }
        for d in docs
    ]


def _extract_org_from_text(text: str) -> Optional[str]:
    """Detect explicit organization mention in a user or assistant message."""
    t_lower = (text or "").lower()
    if "trinity" in t_lower:
        return "Trinity"
    if "chapel" in t_lower:
        return "Chapel Hill"
    if any(k in t_lower for k in ["department of education", "us ed", "u.s. ed", "education handbook", "us_ed"]):
        return "US Department of Education"
    return None


def _needs_contextualization(question: str, history: List[Dict[str, str]]) -> bool:
    """Detect whether a user query is a conversational follow-up referencing prior turns."""
    if not history:
        return False
    q_lower = question.lower().strip()
    pronouns_and_refs = [
        r"\bit\b", r"\bthis\b", r"\bthat\b", r"\bthey\b", r"\bthem\b", r"\bthose\b", r"\bthese\b",
        r"\bsuch\b", r"\babove\b", r"\bwhat about\b", r"\bhow about\b", r"\band for\b", r"\bwhat if\b",
        r"\bexceptions?\b", r"\belaborate\b", r"\bexplain more\b", r"\bmore details\b", r"\bsame\b",
        r"\bthere\b", r"\bthe policy\b", r"\bthis policy\b", r"\bthe handbook\b", r"\bthe document\b",
        r"\bthe rules\b",
    ]
    if any(re.search(p, q_lower) for p in pronouns_and_refs):
        return True
    if len(question.split()) <= 6:
        return True
    # Also contextualize any follow-up that omits an organization name when history already established one
    if not _extract_org_from_text(q_lower):
        recent_text = " ".join(h.get("content", "")[:400] for h in history[-4:])
        if _extract_org_from_text(recent_text):
            return True
    return False


def _deterministic_history_rewrite(question: str, history: List[Dict[str, str]]) -> str:
    """Smart topic and organization carryover for multi-turn follow-ups when LLM is offline."""
    recent_user_qs = [h.get("content", "") for h in reversed(history) if h.get("role") == "user"]
    if not recent_user_qs:
        return question

    last_q = recent_user_qs[0]
    history_user_text = " ".join(recent_user_qs[:3]).lower()
    history_all_text = " ".join(h.get("content", "")[:400] for h in history[-4:]).lower()
    q_lower = question.lower()

    cur_org = _extract_org_from_text(q_lower)
    prev_org = _extract_org_from_text(history_user_text) or _extract_org_from_text(history_all_text)

    # Extract core topic nouns from previous user query
    topics = [
        "airfare", "flight", "air travel", "seat", "upgrade", "cancellation", "gratuity", "tip",
        "advance", "mileage", "hotel", "lodging", "meal", "per diem", "baggage",
        "rental", "authorization", "compensatory", "receipt", "insurance", "tax",
    ]
    cur_topic = next((t for t in topics if t in q_lower), None)
    prev_topic = next((t for t in topics if t in history_user_text), None)
    if not prev_topic and re.search(r"\b(air|class|coach|economy)\b", history_user_text):
        prev_topic = "air travel"

    # Case 1: User switched organization in follow-up ("What about Chapel Hill?")
    if cur_org and not cur_topic and prev_topic:
        return f"What is the {prev_topic} policy under {cur_org}?"

    # Case 2: User asked a follow-up (or clicked a follow-up chip) keeping prior organization
    if prev_org and not cur_org:
        if prev_topic and not cur_topic:
            return f"Regarding {prev_topic} under {prev_org}: {question}"
        return f"Under {prev_org} policy: {question}"

    # Case 3: Pure pronoun/elliptical follow-up ("What are the exceptions?", "How long does that take?")
    if prev_topic:
        return f"Regarding {prev_topic}: {question}"
    return f"{last_q} — Follow-up: {question}"


def _context_aware_followups(
    question: str,
    answer: str,
    retrieved_docs: List[Document],
    target_filename: Optional[str] = None,
) -> List[str]:
    """Generate 3 relevant, non-repetitive follow-up questions grounded in retrieved chunks & scope."""
    combined = (question + " " + answer + " " + " ".join(d.page_content for d in retrieved_docs[:3])).lower()
    scope_label = ""
    if target_filename:
        fn_l = target_filename.lower()
        if "chapel" in fn_l:
            scope_label = " under Chapel Hill policy"
        elif "trinity" in fn_l:
            scope_label = " under Trinity policy"
        elif "us_ed" in fn_l:
            scope_label = " in the US ED handbook"

    candidates: List[str] = []

    if any(k in combined for k in ["airfare", "airline", "flight", "coach", "first-class", "first class"]):
        candidates.extend([
            f"Are there any documented exceptions for business or premium class airfare{scope_label}?",
            f"What receipts or itinerary documents are required for airfare reimbursement{scope_label}?",
            f"Who bears the cost if a traveler upgrades or changes a flight for personal reasons{scope_label}?",
        ])
    if any(k in combined for k in ["gratuity", "tip", "taxi", "shuttle", "rideshare"]):
        candidates.extend([
            f"What ground transportation expenses besides tips are reimbursable{scope_label}?",
            f"Are itemized receipts required for taxi, shuttle, or rideshare trips{scope_label}?",
            f"How are airport parking and highway tolls reimbursed{scope_label}?",
        ])
    if any(k in combined for k in ["authorization", "supervisor", "approve", "approval"]):
        candidates.extend([
            f"What supporting documentation must be attached to a travel authorization request{scope_label}?",
            f"How are deviations from an approved travel authorization reconciled afterward{scope_label}?",
            f"Who reviews and approves travel requests for senior leadership or special cases{scope_label}?",
        ])
    if any(k in combined for k in ["meal", "per diem", "alcohol", "dinner", "breakfast"]):
        candidates.extend([
            f"Are meal receipts still required when a per-diem allowance is used{scope_label}?",
            f"What are the rules on alcohol reimbursement during business travel{scope_label}?",
            f"How are meals covered when included in a conference registration fee{scope_label}?",
        ])
    if any(k in combined for k in ["advance", "disbursed", "reconcil"]):
        candidates.extend([
            f"Who is eligible to request a travel advance{scope_label}?",
            f"Within how many days after returning must travel advances be reconciled{scope_label}?",
            f"What happens if an employee fails to settle an outstanding travel advance on time{scope_label}?",
        ])
    if any(k in combined for k in ["compensatory", "pay period", "forfeit", "mileage", "35-mile", "vehicle", "car", "rental"]):
        candidates.extend([
            f"How is official local travel versus extended travel defined{scope_label}?",
            f"What documentation is needed to claim personal vehicle or rental car travel{scope_label}?",
            f"Are toll charges and parking fees reimbursed separately{scope_label}?",
        ])
    if any(k in combined for k in ["baggage", "luggage", "hotel", "lodging", "receipt"]):
        candidates.extend([
            f"What is the deadline for submitting itemized travel receipts after returning{scope_label}?",
            f"Are excess baggage fees or hotel incidentals reimbursable{scope_label}?",
            f"What happens if a required receipt is lost or unavailable{scope_label}?",
        ])
    if any(k in combined for k in ["cancel", "non-refundable", "penalty"]):
        candidates.extend([
            f"When are airline or hotel cancellation fees reimbursable by the organization{scope_label}?",
            f"Who pays penalties when travel is cancelled for personal convenience{scope_label}?",
            f"How should unused non-refundable ticket credits be tracked and reused{scope_label}?",
        ])

    candidates.extend([
        f"What is the deadline for submitting expense reports and receipts after travel{scope_label}?",
        f"What travel expenses are explicitly non-reimbursable{scope_label}?",
        f"Who has authority to approve policy exceptions{scope_label}?",
    ])

    q_norm = question.lower().strip("? .")
    selected: List[str] = []
    for c in candidates:
        c_clean = c.strip()
        if c_clean.lower().strip("? .") == q_norm:
            continue
        if c_clean not in selected:
            selected.append(c_clean)
        if len(selected) == 3:
            break
    return selected


class LangGraphRAGService:
    """Stateful Adaptive LangGraph + LangChain LCEL orchestrator."""

    def __init__(self):
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _contextualize_and_validate_node(self, state: RAGGraphState) -> Dict[str, Any]:
        """Node 1: Classify conversational vs document Q&A, rewrite history follow-ups, & guard scope."""
        question = state["question"].strip()
        document_id = state.get("document_id")
        history = state.get("history_dicts", [])

        base_reset = {
            "conversational_intent": None,
            "scope_conflict_answer": None,
            "response_type": "answer",
            "retrieved_docs": [],
            "retrieved_chunks": [],
            "context_text": "",
            "answer": "",
            "sources": [],
            "follow_up_questions": [],
        }

        # 1. Check pure conversational / greeting / capability / inventory intent
        conv_intent = _classify_conversational_intent(question)
        if conv_intent:
            return {
                **base_reset,
                "standalone_question": question,
                "conversational_intent": conv_intent,
                "response_type": "conversational",
            }

        # 2. Validate active document filter scope conflicts
        target_filename: Optional[str] = None
        if document_id:
            doc_info = document_registry.get_document(document_id)
            if doc_info:
                target_filename = doc_info.get("filename", "")
                fn_lower = target_filename.lower()
                q_lower = question.lower()

                if "trinity" in q_lower and "trinity" not in fn_lower:
                    return {
                        **base_reset,
                        "standalone_question": question,
                        "target_filename": target_filename,
                        "response_type": "scope_conflict",
                        "scope_conflict_answer": (
                            f"The search is currently filtered to '{target_filename}' ({document_id}), "
                            f"which does not contain Trinity travel policy. "
                            f"Please switch the document filter to 'trinity_travel_policy.pdf' (DOC001) or 'All Documents'."
                        ),
                    }
                if ("chapel" in q_lower or "chapel hill" in q_lower) and "chapel" not in fn_lower:
                    return {
                        **base_reset,
                        "standalone_question": question,
                        "target_filename": target_filename,
                        "response_type": "scope_conflict",
                        "scope_conflict_answer": (
                            f"The search is currently filtered to '{target_filename}' ({document_id}), "
                            f"which does not contain Chapel Hill travel policy. "
                            f"Please switch the document filter to 'chapel_hill_travel_policy.pdf' (DOC003) or 'All Documents'."
                        ),
                    }
                if ("department of education" in q_lower or "us ed" in q_lower or "us education" in q_lower) and "us_ed" not in fn_lower:
                    return {
                        **base_reset,
                        "standalone_question": question,
                        "target_filename": target_filename,
                        "response_type": "scope_conflict",
                        "scope_conflict_answer": (
                            f"The search is currently filtered to '{target_filename}' ({document_id}), "
                            f"which does not contain the US Department of Education travel handbook. "
                            f"Please switch the document filter to 'us_ed_travel_handbook.pdf' (DOC002) or 'All Documents'."
                        ),
                    }

        # 3. Multi-turn query contextualization using LangChain LCEL + smart offline carryover
        standalone_question = question
        if _needs_contextualization(question, history):
            lc_history: List[BaseMessage] = []
            for h in history[-4:]:
                if h.get("role") == "user":
                    lc_history.append(HumanMessage(content=h.get("content", "")))
                else:
                    lc_history.append(AIMessage(content=h.get("content", "")[:250]))

            rewrite_prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "Given a conversation history and the latest user question, rewrite the latest question into a clear, "
                    "self-contained standalone question that preserves any referenced organization or topic. "
                    "Do NOT answer the question. Return ONLY the rewritten question.",
                ),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{question}"),
            ])

            rewrite_llm = GroundedPolicyChatModel(allow_fallback=False, temperature=0.0, max_tokens=80)
            rewritten = (rewrite_prompt | rewrite_llm | StrOutputParser()).invoke({
                "history": lc_history,
                "question": question,
            })

            if rewritten and len(rewritten.strip()) >= 4 and "not available" not in rewritten.lower():
                standalone_clean = rewritten.strip().strip('"')
                # Guarantee organization carryover even if LLM rewrite dropped it
                prev_ctx_text = " ".join(h.get("content", "")[:400] for h in history[-4:])
                prev_org = _extract_org_from_text(prev_ctx_text)
                if prev_org and not _extract_org_from_text(standalone_clean):
                    standalone_clean = f"Under {prev_org} policy: {standalone_clean}"
                standalone_question = standalone_clean
            else:
                standalone_question = _deterministic_history_rewrite(question, history)

        return {
            **base_reset,
            "standalone_question": standalone_question,
            "target_filename": target_filename,
        }

    def _route_after_validation(self, state: RAGGraphState) -> str:
        """Conditional Edge 1: route greetings, scope conflicts, or document retrieval."""
        if state.get("conversational_intent"):
            return "handle_conversational"
        if state.get("scope_conflict_answer"):
            return "handle_conflict"
        return "retrieve"

    def _handle_conversational_node(self, state: RAGGraphState) -> Dict[str, Any]:
        """Respond warmly to greetings, thanks, identity, or uploaded document inventory queries."""
        intent = state.get("conversational_intent", "greeting")
        question = state["question"]
        docs = document_registry.list_documents()
        doc_names = [f"`{d['filename']}` ({d['page_count']} pages)" for d in docs]
        doc_summary = ", ".join(doc_names) if doc_names else "no documents yet"

        # Try natural conversational reply via Cloud/Ollama LLM strictly bounded to assistant role + indexed file list
        conv_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are DocAssist AI, a friendly and professional Document Q&A Assistant. "
                "The user has sent a conversational greeting or meta-question about you or the uploaded files. "
                "Respond warmly and concisely (2-3 sentences). You may mention the currently indexed files: "
                f"[{doc_summary}]. Do NOT answer any external trivia or make up policy rules.",
            ),
            ("human", "{question}"),
        ])
        llm_no_fb = GroundedPolicyChatModel(allow_fallback=False, temperature=0.3, max_tokens=160)
        llm_reply = (conv_prompt | llm_no_fb | StrOutputParser()).invoke({"question": question}).strip()

        if llm_reply:
            ans = llm_reply
        elif intent == "thanks":
            ans = "You're welcome! Let me know if you have any other questions about your uploaded documents."
        elif intent == "inventory":
            if docs:
                bullet_list = "\n".join(f"- **{d['filename']}** (`{d['document_id']}` — {d['page_count']} pages)" for d in docs)
                ans = f"Here are the **{len(docs)} indexed document(s)** currently in my knowledge base:\n{bullet_list}\n\nAsk any question about them and I'll provide page-cited answers!"
            else:
                ans = "There are currently no documents uploaded yet. Click **Upload PDF** in the sidebar to add your first document!"
        elif intent == "identity":
            ans = (
                f"I'm **DocAssist AI**, a RAG-powered Document Q&A Assistant built with LangGraph & LangChain. "
                f"I currently have **{len(docs)} document(s)** indexed ({doc_summary}). Every answer I give is strictly grounded in your uploaded PDFs with clickable page citations."
            )
        else:
            ans = (
                f"Hello! I'm **DocAssist AI**, your Document Q&A Assistant. "
                f"I currently have **{len(docs)} document(s)** ready ({doc_summary}). "
                "Ask me any question about these policies, and I'll answer strictly from the text with exact page citations!"
            )

        return {
            "messages": [AIMessage(content=ans)],
            "answer": ans,
            "sources": [],
            "response_type": "conversational",
        }

    def _handle_conflict_node(self, state: RAGGraphState) -> Dict[str, Any]:
        """Short-circuit node for document scope conflicts."""
        ans = state["scope_conflict_answer"] or ""
        return {
            "messages": [AIMessage(content=ans)],
            "retrieved_docs": [],
            "retrieved_chunks": [],
            "context_text": "",
            "answer": ans,
            "sources": [],
            "response_type": "scope_conflict",
        }

    def _retrieve_node(self, state: RAGGraphState) -> Dict[str, Any]:
        """Node 2: Execute LangChain ChromaHybridRetriever using standalone_question."""
        query = state.get("standalone_question") or state["question"]
        top_k = state.get("top_k", 5)
        document_id = state.get("document_id")

        candidate_k = min(max(top_k + 3, 8), 16)
        retriever = ChromaHybridRetriever(top_k=candidate_k, document_id=document_id)
        docs = retriever.invoke(query)
        chunks = _docs_to_chunk_dicts(docs)
        context_text = rag_engine.format_retrieved_context(chunks)

        return {
            "retrieved_docs": docs,
            "retrieved_chunks": chunks,
            "context_text": context_text,
        }

    def _grade_documents_node(self, state: RAGGraphState) -> Dict[str, Any]:
        """Node 3 (Corrective RAG): Grade & filter candidate LangChain Documents for true relevance."""
        docs = state.get("retrieved_docs", [])
        top_k = state.get("top_k", 5)
        query = (state.get("standalone_question") or state["question"]).lower()

        if not docs:
            return {"retrieved_docs": [], "retrieved_chunks": [], "context_text": ""}

        q_tokens = {
            w for w in re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", query)
            if w not in rag_engine.STOPWORDS
        }

        graded_docs: List[Document] = []
        for rank, d in enumerate(docs):
            txt_l = d.page_content.lower()
            raw_cos = float(d.metadata.get("raw_cosine_similarity", 0.5))
            sim_score = float(d.metadata.get("similarity_score", raw_cos))

            is_toc = ("table of contents" in txt_l) or (txt_l.count("...") >= 3)
            tok_hits = sum(1 for t in q_tokens if t in txt_l) if q_tokens else 1
            grade_score = sim_score + (0.25 * tok_hits) - (0.60 if is_toc else 0.0) - (rank * 0.03)

            if raw_cos >= 0.14 or tok_hits >= 1:
                graded_docs.append(
                    Document(
                        page_content=d.page_content,
                        metadata={**d.metadata, "grade_score": round(grade_score, 4)},
                    )
                )

        graded_docs.sort(key=lambda d: float(d.metadata.get("grade_score", 0.0)), reverse=True)
        selected_docs = graded_docs[:top_k]
        selected_chunks = _docs_to_chunk_dicts(selected_docs)
        context_text = rag_engine.format_retrieved_context(selected_chunks)

        return {
            "retrieved_docs": selected_docs,
            "retrieved_chunks": selected_chunks,
            "context_text": context_text,
        }

    def _route_after_grading(self, state: RAGGraphState) -> str:
        """Conditional Edge 2: branch cleanly if no relevant documents pass grading."""
        if not state.get("retrieved_docs"):
            return "handle_empty"
        return "generate"

    def _handle_empty_node(self, state: RAGGraphState) -> Dict[str, Any]:
        """Handle empty retrieval gracefully without calling LLM."""
        ans = "Not found — the requested information is not available in the provided documents."
        return {
            "messages": [AIMessage(content=ans)],
            "answer": ans,
            "sources": [],
            "response_type": "not_found",
        }

    def _generate_node(self, state: RAGGraphState) -> Dict[str, Any]:
        """Node 4: Build ChatPromptTemplate with history & execute strict grounded LCEL chain."""
        question = state["question"]
        standalone_q = state.get("standalone_question") or question
        chunks = state.get("retrieved_chunks", [])
        context_text = state.get("context_text", "")
        history = state.get("history_dicts", [])

        lc_history: List[BaseMessage] = []
        for h in history[-4:]:
            if h.get("role") == "user":
                lc_history.append(HumanMessage(content=h.get("content", "")))
            else:
                lc_history.append(AIMessage(content=h.get("content", "")[:350]))

        rag_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a precise, strictly grounded Document Q&A Assistant.\n"
                "Follow these mandatory rules for EVERY response:\n"
                "1. STRICT CONTEXT GROUNDING: Answer ONLY using facts, rules, rates, numbers, classifications, and exceptions "
                "explicitly stated in the Context excerpts below. NEVER use external knowledge, memory, or assumptions.\n"
                "2. WHEN TO REFUSE VS ANSWER: Answer directly whenever the Context contains relevant rules or categories for the question "
                "(even if the policy uses slightly different wording, e.g. 'allowable upgrades' vs 'Premium Economy Seats are an allowable expense'). "
                "NEVER start with 'Not found' if your answer proceeds to quote policy facts that address the question! "
                "Respond starting with 'Not found — the requested information is not available in the provided documents.' ONLY when the "
                "Context genuinely does NOT cover the requested subject or rate, and keep such refusals concise (1-2 sentences).\n"
                "3. NO CROSS-DOCUMENT MIXING: Keep rules separated by organization/document. When multiple documents apply, "
                "attribute each policy explicitly by organization/document.\n"
                "4. PRECISION & COMPLETENESS: Quote exact figures, percentages, timeframes, seat classes, and conditions verbatim "
                "formatted cleanly with Markdown headings/bullets. Do NOT append raw internal chunk IDs like `Chunk DOC001_P4_C5` in your answer; "
                "clickable page citations are rendered separately.",
            ),
            MessagesPlaceholder(variable_name="history"),
            (
                "human",
                "Context:\n{context}\n\n"
                "Question:\n{question}",
            ),
        ])

        chat_model = GroundedPolicyChatModel(
            fallback_question=standalone_q,
            fallback_chunks=chunks,
            allow_fallback=True,
        )

        chain = rag_prompt | chat_model | StrOutputParser()
        answer = chain.invoke({
            "history": lc_history,
            "context": context_text,
            "question": question,
        }).strip()

        if not answer:
            answer = "Not found — the requested information is not available in the provided documents."

        # Strip contradictory "Not found — ..." banner if the model proceeded to quote rich policy facts
        answer = rag_engine.reconcile_hybrid_response(answer=answer, retrieved_chunks=chunks, question=standalone_q)

        is_unavailable = rag_engine.is_unavailable_answer(answer)
        citations = rag_engine.extract_citations(
            answer=answer,
            retrieved_chunks=chunks,
            question=standalone_q,
        )

        return {
            "messages": [AIMessage(content=answer)],
            "answer": answer,
            "sources": citations,
            "response_type": "not_found" if is_unavailable else "answer",
        }

    def _evaluate_node(self, state: RAGGraphState) -> Dict[str, Any]:
        """Node 5: Run RealTimeEvaluator on every generated response."""
        query_for_eval = state.get("standalone_question") or state["question"]
        eval_metrics = real_time_evaluator.evaluate(
            question=query_for_eval,
            answer=state.get("answer", ""),
            retrieved_chunks=state.get("retrieved_chunks", []),
            sources=state.get("sources", []),
            scope_conflict=bool(state.get("scope_conflict_answer")),
            conversational=bool(state.get("conversational_intent")),
        )
        return {"evaluation": eval_metrics}

    def _route_after_evaluate(self, state: RAGGraphState) -> str:
        """Conditional Edge 3: Generate 3 follow-up questions ONLY when question was answered from docs."""
        if state.get("response_type") == "answer" and len(state.get("sources", [])) > 0:
            return "suggest_followups"
        return "done_no_followups"

    def _suggest_followups_node(self, state: RAGGraphState) -> Dict[str, Any]:
        """Node 6: Generate 3 grounded follow-up questions exclusively for answered queries."""
        question = state.get("standalone_question") or state["question"]
        answer = state.get("answer", "")
        docs = state.get("retrieved_docs", [])
        sources = state.get("sources", [])
        target_filename = state.get("target_filename")

        # Infer dominant document filename when searching across All Documents so follow-ups name the exact policy
        if not target_filename and sources:
            unique_cited_docs = {s.document for s in sources}
            if len(unique_cited_docs) == 1:
                target_filename = next(iter(unique_cited_docs))

        full_context_excerpt = "\n\n".join(d.page_content for d in docs[:4])[:2200]
        scope_instruction = (
            f"All questions MUST explicitly name the organization/policy from '{target_filename}' "
            f"(e.g., '... under Trinity policy?' or '... under Chapel Hill policy?') and be directly answerable by it."
            if target_filename
            else "Each question should explicitly name the relevant policy/organization and ask only about rules covered in the context."
        )

        followup_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Generate exactly 3 concise, self-contained follow-up questions a user would logically ask next "
                "based strictly on topics present in the retrieved policy excerpts and answer. "
                f"{scope_instruction} "
                "Format as a numbered list:\n1. Question?\n2. Question?\n3. Question?",
            ),
            (
                "human",
                "User Question: {question}\n\n"
                "Assistant Answer: {answer}\n\n"
                "Retrieved Context:\n{context}\n\n"
                "Provide 3 follow-up questions:",
            ),
        ])

        followups: List[str] = []
        try:
            llm_no_fb = GroundedPolicyChatModel(allow_fallback=False, temperature=0.25, max_tokens=220)
            raw = (followup_prompt | llm_no_fb | StrOutputParser()).invoke({
                "question": question,
                "answer": answer[:500],
                "context": full_context_excerpt,
            })
            if raw:
                parsed = [
                    re.sub(r"^\d+[\.\)]\s*", "", line).strip(" -*")
                    for line in raw.splitlines()
                    if "?" in line and len(line.strip()) > 10
                ]
                q_norm = question.lower().strip("? .")
                for p in parsed:
                    if p.lower().strip("? .") != q_norm and p not in followups:
                        followups.append(p)
                    if len(followups) == 3:
                        break
        except Exception:
            pass

        if len(followups) < 3:
            smart_defaults = _context_aware_followups(question, answer, docs, target_filename)
            for d in smart_defaults:
                if d not in followups:
                    followups.append(d)
                if len(followups) == 3:
                    break

        return {"follow_up_questions": followups[:3]}

    def _build_graph(self):
        """Construct and compile stateful Adaptive LangGraph StateGraph with MemorySaver."""
        builder = StateGraph(RAGGraphState)

        builder.add_node("contextualize_and_validate", self._contextualize_and_validate_node)
        builder.add_node("handle_conversational", self._handle_conversational_node)
        builder.add_node("handle_conflict", self._handle_conflict_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("grade_documents", self._grade_documents_node)
        builder.add_node("handle_empty", self._handle_empty_node)
        builder.add_node("generate", self._generate_node)
        builder.add_node("evaluate", self._evaluate_node)
        builder.add_node("suggest_followups", self._suggest_followups_node)

        builder.add_edge(START, "contextualize_and_validate")
        builder.add_conditional_edges(
            "contextualize_and_validate",
            self._route_after_validation,
            {
                "handle_conversational": "handle_conversational",
                "handle_conflict": "handle_conflict",
                "retrieve": "retrieve",
            },
        )
        builder.add_edge("handle_conversational", "evaluate")
        builder.add_edge("handle_conflict", "evaluate")
        builder.add_edge("retrieve", "grade_documents")
        builder.add_conditional_edges(
            "grade_documents",
            self._route_after_grading,
            {
                "handle_empty": "handle_empty",
                "generate": "generate",
            },
        )
        builder.add_edge("handle_empty", "evaluate")
        builder.add_edge("generate", "evaluate")
        builder.add_conditional_edges(
            "evaluate",
            self._route_after_evaluate,
            {
                "suggest_followups": "suggest_followups",
                "done_no_followups": END,
            },
        )
        builder.add_edge("suggest_followups", END)

        return builder.compile(checkpointer=self.checkpointer)

    def get_graph_mermaid(self) -> str:
        """Return live Mermaid topology string from the compiled LangGraph graph."""
        try:
            return self.graph.get_graph().draw_mermaid()
        except Exception:
            return "graph TD; START-->contextualize_and_validate-->retrieve-->grade_documents-->generate-->evaluate-->END;"

    def run(
        self,
        question: str,
        document_id: Optional[str] = None,
        top_k: int = 5,
        history: Optional[List[ChatMessage]] = None,
        session_id: Optional[str] = None,
        persist_history: bool = True,
    ) -> QuestionResponse:
        """Execute full Adaptive LangGraph + LangChain pipeline with persistent session memory."""
        start_ts = time.perf_counter()

        # Assign persistent session ID BEFORE invoking LangGraph so MemorySaver thread_id matches Turn 1..N
        active_sid = session_id or (
            f"conv_{uuid.uuid4().hex[:12]}" if persist_history else f"ephemeral_{int(time.time() * 1000)}"
        )

        # Hydrate history from ConversationStore if session_id existed or caller passed explicit turns
        history_dicts: List[Dict[str, str]] = []
        if session_id:
            stored_turns = conversation_store.get_history_messages(session_id, limit_turns=6)
            if stored_turns:
                history_dicts = stored_turns
        if not history_dicts and history:
            history_dicts = [{"role": h.role, "content": h.content} for h in history]

        config = {"configurable": {"thread_id": active_sid}}
        initial_state: RAGGraphState = {
            "messages": [HumanMessage(content=question)],
            "question": question,
            "history_dicts": history_dicts,
            "document_id": document_id,
            "top_k": top_k,
            "session_id": active_sid,
        }

        final_state = self.graph.invoke(initial_state, config=config)
        elapsed_ms = int((time.perf_counter() - start_ts) * 1000)

        answer = final_state["answer"]
        sources = final_state["sources"]
        evaluation = final_state["evaluation"]
        followups = final_state.get("follow_up_questions", [])
        standalone_q = final_state.get("standalone_question")
        resp_type = final_state.get("response_type", "answer")

        persisted_sid = active_sid if persist_history else session_id
        persisted_mid = None
        if persist_history:
            saved = conversation_store.append_turn(
                session_id=active_sid,
                question=question,
                answer=answer,
                sources=sources,
                evaluation=evaluation,
                follow_up_questions=followups,
                document_id=document_id,
                standalone_question=standalone_q if standalone_q != question else None,
                elapsed_ms=elapsed_ms,
                response_type=resp_type,
            )
            persisted_sid = saved["session_id"]
            persisted_mid = saved["message_id"]

        return QuestionResponse(
            answer=answer,
            sources=sources,
            evaluation=evaluation,
            follow_up_questions=followups,
            session_id=persisted_sid,
            message_id=persisted_mid,
            standalone_question=standalone_q if standalone_q != question else None,
            response_type=resp_type,
        )

    def improve_answer(
        self,
        question: str,
        previous_answer: str,
        reason: Optional[str] = None,
        document_id: Optional[str] = None,
        top_k: int = 8,
        session_id: Optional[str] = None,
        message_id: Optional[str] = None,
    ) -> QuestionResponse:
        """Dislike -> Auto-Improve Pipeline: Deeper retrieval, adjacent chunk stitching, and targeted re-generation."""
        start_ts = time.perf_counter()
        critique = (reason or "Make the answer more complete, strictly accurate, and well-cited.").strip()

        history_dicts = conversation_store.get_history_messages(session_id, limit_turns=6) if session_id else []
        standalone_q = question
        if _needs_contextualization(question, history_dicts):
            standalone_q = _deterministic_history_rewrite(question, history_dicts)

        # Deeper retrieval + adjacent chunk expansion
        expanded_k = min(max(top_k + 4, 10), 16)
        retriever = ChromaHybridRetriever(top_k=expanded_k, document_id=document_id)
        docs = retriever.invoke(standalone_q)
        chunks = _docs_to_chunk_dicts(docs)

        # Reuse corrective grading logic with slightly larger cap
        graded_state = self._grade_documents_node({
            "question": question,
            "standalone_question": standalone_q,
            "retrieved_docs": docs,
            "top_k": min(max(top_k, 7), 10),
        })
        selected_docs = graded_state.get("retrieved_docs", [])
        selected_chunks = graded_state.get("retrieved_chunks", [])
        context_text = graded_state.get("context_text", "")

        if not selected_chunks:
            ans = "Not found — the requested information is not available in the provided documents."
            citations: List[SourceCitation] = []
            resp_type = "not_found"
        else:
            improve_prompt = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "You are upgrading a previously disliked RAG answer using expanded Context excerpts from the uploaded documents.\n"
                    "Follow these strict rules:\n"
                    "1. Fix the specific flaw identified by the user ('Improvement Goal'):\n"
                    "   - If 'Incomplete': extract EVERY relevant rule, dollar cap, percentage, deadline, eligibility rule, and exception verbatim.\n"
                    "   - If 'Wrong Citation' or verification issue: double-check every claim strictly against exact Context pages and drop unsupported assumptions.\n"
                    "   - If 'Off-topic': answer the exact user question concisely upfront with clean structured bullets.\n"
                    "2. STRICT GROUNDING: Rely ONLY on the Context excerpts below. NEVER hallucinate outside facts.\n"
                    "3. NEVER prefix 'Not found — ...' if the Context contains relevant policy provisions; state clearly what the documents permit, prohibit, or omit.\n"
                    "4. Do NOT print raw internal chunk IDs like `Chunk DOC001_P4_C5` in the answer.",
                ),
                (
                    "human",
                    "Original Question: {question}\n"
                    "Resolved Context Question: {standalone_question}\n"
                    "Improvement Goal / Critique: {critique}\n\n"
                    "Previous Answer (to improve upon):\n{previous_answer}\n\n"
                    "Expanded Retrieved Context:\n{context}\n\n"
                    "Provide an improved, more complete, verified answer strictly from the Context above:",
                ),
            ])

            chat_model = GroundedPolicyChatModel(
                fallback_question=standalone_q,
                fallback_chunks=selected_chunks,
                fallback_max_sentences=6,
                fallback_critique=critique,
                allow_fallback=True,
                max_tokens=900,
                temperature=0.0,
            )
            chain = improve_prompt | chat_model | StrOutputParser()
            ans = chain.invoke({
                "question": question,
                "standalone_question": standalone_q,
                "critique": critique,
                "previous_answer": previous_answer[:900],
                "context": context_text,
            }).strip()

            if not ans:
                ans = "Not found — the requested information is not available in the provided documents."

            ans = rag_engine.reconcile_hybrid_response(answer=ans, retrieved_chunks=selected_chunks, question=standalone_q)
            is_unavail = rag_engine.is_unavailable_answer(ans)
            citations = rag_engine.extract_citations(
                answer=ans,
                retrieved_chunks=selected_chunks,
                question=standalone_q,
            )
            resp_type = "not_found" if is_unavail else "answer"

        evaluation = real_time_evaluator.evaluate(
            question=standalone_q,
            answer=ans,
            retrieved_chunks=selected_chunks,
            sources=citations,
        )

        followups: List[str] = []
        if resp_type == "answer" and len(citations) > 0:
            target_filename = None
            if document_id:
                d_info = document_registry.get_document(document_id)
                if d_info:
                    target_filename = d_info.get("filename")
            fu_state = self._suggest_followups_node({
                "question": question,
                "standalone_question": standalone_q,
                "answer": ans,
                "retrieved_docs": selected_docs,
                "sources": citations,
                "target_filename": target_filename,
            })
            followups = fu_state.get("follow_up_questions", [])

        elapsed_ms = int((time.perf_counter() - start_ts) * 1000)

        if session_id and message_id:
            conversation_store.update_turn_answer(
                session_id=session_id,
                message_id=message_id,
                answer=ans,
                sources=citations,
                evaluation=evaluation,
                follow_up_questions=followups,
                standalone_question=standalone_q if standalone_q != question else None,
                response_type=resp_type,
                elapsed_ms=elapsed_ms,
            )

        feedback_store.record_feedback(
            question=question,
            answer=previous_answer,
            rating="dislike",
            message_id=message_id,
            document_id=document_id,
            comment=f"{critique} [Regenerated improved answer]",
            session_id=session_id,
        )

        return QuestionResponse(
            answer=ans,
            sources=citations,
            evaluation=evaluation,
            follow_up_questions=followups,
            session_id=session_id,
            message_id=message_id,
            standalone_question=standalone_q if standalone_q != question else None,
            response_type=resp_type,
            improved=True,
        )


langgraph_rag = LangGraphRAGService()
