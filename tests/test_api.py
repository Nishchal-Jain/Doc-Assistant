import io
import sys
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app
from app.services.conversation_store import conversation_store
from app.services.feedback_store import feedback_store

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolate_test_stores(tmp_path, monkeypatch):
    """Ensure API tests never pollute production data/conversations.json or user_feedback.json."""
    conv_file = tmp_path / "test_conversations.json"
    fb_file = tmp_path / "test_feedback.json"
    monkeypatch.setattr(conversation_store, "storage_path", conv_file)
    monkeypatch.setattr(feedback_store, "storage_path", fb_file)
    conversation_store._ensure_file()
    feedback_store._ensure_file()
    yield


def test_health_endpoint():
    """Verify health endpoint returns status and vector metrics."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "chroma_vectors" in data
    assert "ollama_connected" in data
    assert data["chroma_vectors"] >= 0


def test_root_endpoint():
    """Verify root endpoint serves the frontend HTML and /api returns endpoints."""
    response = client.get("/")
    assert response.status_code == 200

    api_resp = client.get("/api")
    assert api_resp.status_code == 200
    data = api_resp.json()
    assert data["status"] == "online"
    assert "endpoints" in data


def test_list_documents():
    """Verify documents list endpoint returns registry documents."""
    response = client.get("/documents")
    assert response.status_code == 200
    data = response.json()
    assert "total" in data
    assert "documents" in data
    assert isinstance(data["documents"], list)


def test_ask_valid_question():
    """Verify asking a valid question returns a grounded answer and sources."""
    payload = {
        "question": "What is the maximum allowable gratuity percentage for taxi or shuttle services?",
        "top_k": 5,
    }
    response = client.post("/ask", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert "20%" in data["answer"]
    assert len(data["sources"]) > 0
    assert "document" in data["sources"][0]
    assert "page" in data["sources"][0]


def test_ask_out_of_document_question():
    """Verify out-of-document question declares unavailability, returns empty sources and NO follow-up questions."""
    payload = {
        "question": "Can university travel expenses be reimbursed in cryptocurrency or Bitcoin?",
        "top_k": 5,
    }
    response = client.post("/ask", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "information is not available" in data["answer"].lower()
    assert data["sources"] == []
    assert data["follow_up_questions"] == []
    assert data["response_type"] == "not_found"


def test_ask_empty_question_validation():
    """Verify empty question string triggers validation error."""
    payload = {
        "question": "   ",
        "top_k": 5,
    }
    response = client.post("/ask", json=payload)
    assert response.status_code == 422 or response.status_code == 400


def test_upload_non_pdf_file_validation():
    """Verify non-PDF file upload is rejected with 400 Bad Request."""
    file_content = b"This is a plain text file, not a PDF."
    files = {"file": ("test.txt", io.BytesIO(file_content), "text/plain")}
    response = client.post("/documents/upload", files=files)
    assert response.status_code == 400
    assert "Invalid file format" in response.json()["detail"]


def test_view_pdf_and_page_image_endpoints():
    """Verify PDF file streaming and exact page image rendering endpoints (Step 13 & 14)."""
    # 1. Test PDF inline streaming
    pdf_resp = client.get("/documents/file/trinity_travel_policy.pdf")
    assert pdf_resp.status_code == 200
    assert "application/pdf" in pdf_resp.headers["content-type"]

    # 2. Test exact page PNG rendering
    page_resp = client.get("/documents/file/trinity_travel_policy.pdf/page/6/image")
    assert page_resp.status_code == 200
    assert page_resp.headers["content-type"] == "image/png"
    assert page_resp.headers.get("x-current-page") == "6"
    assert int(page_resp.headers.get("x-total-pages", "0")) > 0
    assert len(page_resp.content) > 1000  # valid image payload


def test_delete_document_not_found():
    """Verify deleting a non-existent document returns 404."""
    response = client.delete("/documents/DOC999999")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_followup_questions_and_history():
    """Verify LangGraph RAG returns 3 follow-up questions, multi-turn history resolution, and 5-metric evaluation."""
    payload = {
        "question": "What class of air travel is required?",
        "history": [
            {"role": "user", "content": "Hello, I have questions about business travel."},
            {"role": "assistant", "content": "I can help answer questions regarding official travel policies."},
        ],
        "top_k": 3,
    }
    response = client.post("/ask", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "follow_up_questions" in data
    assert len(data["follow_up_questions"]) == 3
    assert data["session_id"] is not None
    assert data["message_id"] is not None

    ev = data["evaluation"]
    assert ev is not None
    for field in ["context_relevance", "groundedness", "faithfulness", "citation_accuracy", "completeness", "composite_score"]:
        assert field in ev
        assert 0.0 <= ev[field] <= 1.0
    assert ev.get("evaluation_notes")

    # Follow-up question inside the persisted session
    sid = data["session_id"]
    resp2 = client.post("/ask", json={"question": "What about exceptions?", "session_id": sid, "top_k": 3})
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["session_id"] == sid
    assert len(data2["follow_up_questions"]) == 3

    # Verify Conversation History CRUD endpoints
    list_resp = client.get("/conversations")
    assert list_resp.status_code == 200
    assert any(c["session_id"] == sid for c in list_resp.json()["conversations"])

    detail_resp = client.get(f"/conversations/{sid}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert len(detail["turns"]) == 2

    # Clean up test session
    del_resp = client.delete(f"/conversations/{sid}")
    assert del_resp.status_code == 200


def test_user_feedback_toggle_and_persistence():
    """Verify POST /feedback supports toggling like/dislike by message_id and GET /feedback/stats."""
    # Create a quick conversation turn first
    ask_resp = client.post("/ask", json={"question": "What is the 20% gratuity rule?", "top_k": 3})
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    sid = ask_data["session_id"]
    mid = ask_data["message_id"]

    # 1. Submit like
    like_payload = {
        "question": "What is the 20% gratuity rule?",
        "answer": ask_data["answer"],
        "rating": "like",
        "message_id": mid,
        "session_id": sid,
        "comment": "Accurate and cited well",
    }
    resp = client.post("/feedback", json=like_payload)
    assert resp.status_code == 200
    assert resp.json()["likes"] >= 1

    # 2. Toggle same message to dislike with reason
    dislike_payload = {
        "question": "What is the 20% gratuity rule?",
        "answer": ask_data["answer"],
        "rating": "dislike",
        "message_id": mid,
        "session_id": sid,
        "comment": "Incomplete answer",
    }
    resp2 = client.post("/feedback", json=dislike_payload)
    assert resp2.status_code == 200
    assert resp2.json()["dislikes"] >= 1

    # Verify turn stored updated rating inside conversation history
    conv = client.get(f"/conversations/{sid}").json()
    assert conv["turns"][0]["feedback"] == "dislike"
    assert conv["turns"][0]["feedback_comment"] == "Incomplete answer"

    # 3. Retrieve stats
    stats_resp = client.get("/feedback/stats")
    assert stats_resp.status_code == 200
    stats = stats_resp.json()
    assert stats["total_feedback"] >= 1
    assert "satisfaction_rate" in stats

    # Cleanup test conversation
    client.delete(f"/conversations/{sid}")


def test_realtime_evaluator_catches_hallucinations():
    """Verify RealTimeEvaluator detects ungrounded numbers/claims and evaluates any generation."""
    from app.services.evaluator import real_time_evaluator
    from app.schemas import SourceCitation

    mock_chunks = [
        {
            "text": "Commercial airline tickets should be purchased at least 21 days prior to departure.",
            "metadata": {"filename": "trinity_travel_policy.pdf", "page_number": 4, "raw_cosine_similarity": 0.72},
        }
    ]
    sources = [SourceCitation(document="trinity_travel_policy.pdf", page=4)]

    good_eval = real_time_evaluator.evaluate(
        question="How many days in advance must flights be booked?",
        answer="Commercial airline tickets must be purchased at least 21 days prior to departure.",
        retrieved_chunks=mock_chunks,
        sources=sources,
    )
    hallucinated_eval = real_time_evaluator.evaluate(
        question="How many days in advance must flights be booked?",
        answer="Tickets must be booked 99 days ahead and include a $4500 bonus stipend for astronauts.",
        retrieved_chunks=mock_chunks,
        sources=sources,
    )

    assert good_eval.faithfulness > hallucinated_eval.faithfulness
    assert good_eval.groundedness > hallucinated_eval.groundedness
    assert good_eval.composite_score > hallucinated_eval.composite_score


def test_graph_architecture_and_clean_airfare_answer():
    """Verify live LangGraph topology endpoint and clean coach/economy air travel answer."""
    arch_resp = client.get("/graph/architecture")
    assert arch_resp.status_code == 200
    arch = arch_resp.json()
    assert "grade_documents" in arch["mermaid"]
    assert "suggest_followups" in arch["mermaid"]

    ask_resp = client.post("/ask", json={"question": "What class of air travel is required?", "top_k": 5})
    assert ask_resp.status_code == 200
    ans = ask_resp.json()["answer"].lower()
    assert "coach" in ans or "economy" in ans
    assert not ans.startswith("(d)")


def test_arbitrary_user_queries_and_not_found_guard():
    """Verify arbitrary out-of-domain queries return clean Not Found and valid open-ended queries get high confidence."""
    # Unanswerable query containing generic words like 'maximum' and 'limit'
    r_oof = client.post("/ask", json={"question": "What is the maximum speed limit on Mars?", "top_k": 5})
    assert r_oof.status_code == 200
    d_oof = r_oof.json()
    assert "not found" in d_oof["answer"].lower() or "not available" in d_oof["answer"].lower()
    assert d_oof["sources"] == []
    assert d_oof["follow_up_questions"] == []
    assert d_oof["response_type"] == "not_found"
    assert d_oof["evaluation"]["verdict"] == "Out-of-Domain Refusal"
    assert d_oof["evaluation"]["context_relevance"] <= 0.45

    # Open-ended valid query not in the 16 benchmark suite -> HAS answer, sources, AND 3 follow-ups
    r_car = client.post("/ask", json={"question": "Can I claim mileage for driving my personal car?", "top_k": 5})
    assert r_car.status_code == 200
    d_car = r_car.json()
    assert d_car["response_type"] == "answer"
    assert d_car["evaluation"]["verdict"] in ("High Confidence", "Pass")
    assert d_car["evaluation"]["groundedness"] >= 0.80
    assert len(d_car["sources"]) > 0
    assert len(d_car["follow_up_questions"]) == 3


def test_conversational_greetings_vs_rag_isolation_and_multiturn():
    """Verify greetings respond naturally without breaking strict RAG anti-hallucination or multi-turn memory."""
    # 1. Pure greeting ("Hello") -> natural conversational reply, no sources, no follow-ups
    r_hi = client.post("/ask", json={"question": "Hello"})
    assert r_hi.status_code == 200
    d_hi = r_hi.json()
    assert d_hi["response_type"] == "conversational"
    assert d_hi["sources"] == []
    assert d_hi["follow_up_questions"] == []
    assert d_hi["evaluation"]["verdict"] == "Conversational"
    assert "docassist" in d_hi["answer"].lower() or "hello" in d_hi["answer"].lower()

    # 2. Greeting + real question -> still executes full RAG!
    r_hybrid = client.post("/ask", json={"question": "Hi, what is the maximum allowable gratuity percentage?"})
    assert r_hybrid.status_code == 200
    d_hybrid = r_hybrid.json()
    assert d_hybrid["response_type"] == "answer"
    assert "20%" in d_hybrid["answer"]
    assert len(d_hybrid["sources"]) > 0
    assert len(d_hybrid["follow_up_questions"]) == 3

    # 3. General knowledge question ("What is the capital of France?") -> strictly refused!
    r_gen = client.post("/ask", json={"question": "What is the capital of France?"})
    assert r_gen.status_code == 200
    d_gen = r_gen.json()
    assert d_gen["response_type"] == "not_found"
    assert "paris" not in d_gen["answer"].lower()
    assert d_gen["sources"] == []
    assert d_gen["follow_up_questions"] == []

    # 4. Multi-turn chat history carryover across turns in the same session_id
    r_t1 = client.post("/ask", json={"question": "What is Trinity's airfare policy?"})
    assert r_t1.status_code == 200
    sid = r_t1.json()["session_id"]

    r_t2 = client.post("/ask", json={"question": "What about cancellations?", "session_id": sid})
    assert r_t2.status_code == 200
    d_t2 = r_t2.json()
    assert d_t2["session_id"] == sid
    assert d_t2["standalone_question"] is not None
    assert "trinity" in d_t2["standalone_question"].lower()
    assert d_t2["response_type"] == "answer"
    assert len(d_t2["follow_up_questions"]) == 3


def test_partial_caveat_and_inline_source_not_misgraded():
    """Verify multi-part answers containing a partial caveat or inline source ID retain citations & high scores."""
    from app.services.evaluator import real_time_evaluator
    from app.services.rag_engine import rag_engine
    from app.schemas import SourceCitation

    mock_chunks = [
        {
            "text": "The advance request must be submitted at least two weeks prior to the departure date, and paid no more than 15 business days prior to travel.",
            "metadata": {"filename": "trinity_travel_policy.pdf", "page_number": 4, "raw_cosine_similarity": 0.68},
        },
        {
            "text": "Travel advance requests must be made no later than 3 working days prior to travel and deposited via direct deposit.",
            "metadata": {"filename": "us_ed_travel_handbook.pdf", "page_number": 40, "raw_cosine_similarity": 0.64},
        },
    ]

    # Case A: Rich multi-org answer with partial "does not specify" note at the end
    rich_ans = (
        "The documents specify different travel advance timelines by organization:\n\n"
        "**Trinity Travel Policy** (trinity_travel_policy.pdf, Page 4):\n"
        "- Requests must be submitted at least two weeks prior to departure and paid no more than 15 business days prior.\n\n"
        "**US ED Travel Handbook** (us_ed_travel_handbook.pdf, Page 40):\n"
        "- Requests must be made no later than 3 working days prior to travel; however, the handbook does not specify an exact payout window in business days."
    )
    assert rag_engine.is_unavailable_answer(rich_ans) is False
    cites = rag_engine.extract_citations(rich_ans, mock_chunks, question="What is the deadline for travel advances?")
    assert len(cites) >= 2

    ev_rich = real_time_evaluator.evaluate(
        question="What is the deadline for travel advances and how many business days before travel is it paid?",
        answer=rich_ans,
        retrieved_chunks=mock_chunks,
        sources=cites,
    )
    assert ev_rich.verdict in ("High Confidence", "Pass")

    # Case B: Inline "**Source:** trinity_travel_policy.pdf, Page 4, Chunk DOC001_P4_C5" footer must not trigger [001] warning
    src_ans = (
        "According to the Trinity travel policy, tickets should be purchased at least 21 days prior to departure "
        "in order to receive favorable rates.\n\n**Source:** trinity_travel_policy.pdf, Page 4, Chunk DOC001_P4_C5"
    )
    chunk_21 = [
        {
            "text": "Commercial airline tickets should be purchased at least 21 days prior to departure in order to receive favorable rates.",
            "metadata": {"filename": "trinity_travel_policy.pdf", "page_number": 4, "raw_cosine_similarity": 0.72},
        }
    ]
    ev_src = real_time_evaluator.evaluate(
        question="How many days in advance must tickets be booked?",
        answer=src_ans,
        retrieved_chunks=chunk_21,
        sources=[SourceCitation(document="trinity_travel_policy.pdf", page=4)],
    )
    assert ev_src.groundedness >= 0.85
    assert ev_src.faithfulness >= 0.85
    assert ev_src.verdict == "High Confidence"


def test_followup_seat_classes_keeps_citations_and_hybrid_reconciliation():
    """Follow-up queries and hybrid 'Not found — ... [policy facts]' answers must retain clickable citations."""
    from app.services.rag_engine import rag_engine

    # 1. Turn 1 establishes Trinity airfare policy context
    t1 = client.post("/ask", json={"question": "What is the trinity airfare policy"})
    assert t1.status_code == 200
    d1 = t1.json()
    sid = d1["session_id"]
    assert d1["response_type"] == "answer"
    assert len(d1["sources"]) > 0

    # 2. Turn 2 mimics clicking a generic follow-up phrasing ("under the policy")
    fq = "Which specific airline seat classes are considered allowable upgrades under the policy?"
    t2 = client.post("/ask", json={"question": fq, "session_id": sid})
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["response_type"] == "answer"
    assert "premium economy" in d2["answer"].lower()
    assert any(s["document"] == "trinity_travel_policy.pdf" and s["page"] == 4 for s in d2["sources"])
    assert len(d2["follow_up_questions"]) == 3

    # 3. Direct check on reconcile_hybrid_response against contradictory LLM prefix + rich policy bullets
    hybrid_raw = (
        "Not found — the requested information is not available in the provided documents.\n\n"
        "The documents specify that **Premium Economy Seats** are an allowable expense, explicitly listing:\n"
        "* American Airlines Preferred Seats and Main Cabin Extra Seats\n"
        "* Delta Airlines Main Cabin and Delta Comfort+\n"
        "* United Airlines Economy Plus\n\n"
        "However, Business Class and First Class seating are NOT reimbursable upgrades."
    )
    chunks = [
        {
            "text": "Upgrades: Premium Economy Seats (e.g. American Airlines Preferred Seats and Main Cabin Extra Seats, Delta Airlines Main Cabin and Delta Comfort+, and United Airlines Economy Plus) are an allowable expense on flights. Business Class and First Class seating are NOT reimbursable upgrades.",
            "metadata": {"filename": "trinity_travel_policy.pdf", "page_number": 4, "raw_cosine_similarity": 0.78},
        }
    ]
    cleaned = rag_engine.reconcile_hybrid_response(hybrid_raw, chunks, fq)
    assert not cleaned.lower().startswith("not found")
    assert "Premium Economy Seats" in cleaned
    assert rag_engine.is_unavailable_answer(cleaned) is False
    cites = rag_engine.extract_citations(cleaned, chunks, question=fq)
    assert len(cites) == 1
    assert cites[0].document == "trinity_travel_policy.pdf" and cites[0].page == 4


def test_dislike_improve_endpoint_regenerates_and_persists():
    """Verify Dislike -> Auto-Improve regenerates a fuller, cited answer and updates persisted session."""
    r1 = client.post("/ask", json={"question": "What is Trinity's airfare and baggage policy?"})
    assert r1.status_code == 200
    d1 = r1.json()
    sid = d1["session_id"]
    mid = d1["message_id"]

    imp = client.post(
        "/ask/improve",
        json={
            "question": "What is Trinity's airfare and baggage policy?",
            "previous_answer": d1["answer"],
            "reason": "Incomplete answer — include all missing rules, dollar limits, and exceptions",
            "top_k": 8,
            "session_id": sid,
            "message_id": mid,
        },
    )
    assert imp.status_code == 200
    d_imp = imp.json()
    assert d_imp["improved"] is True
    assert d_imp["response_type"] == "answer"
    assert len(d_imp["sources"]) >= 1
    assert len(d_imp["follow_up_questions"]) == 3
    assert d_imp["evaluation"]["verdict"] in ("High Confidence", "Pass")

    # Verify session turn was updated in place & feedback logged
    conv = client.get(f"/conversations/{sid}")
    assert conv.status_code == 200
    turns = conv.json()["turns"]
    assert len(turns) == 1
    assert turns[0]["improved"] is True
    assert turns[0]["answer"] == d_imp["answer"]

    stats = client.get("/feedback/stats").json()
    assert stats["dislikes"] >= 1







