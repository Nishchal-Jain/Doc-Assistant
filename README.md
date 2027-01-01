# DocAssist AI — LangGraph + LangChain Document Q&A Assistant

A production-grade, end-to-end **Document Question & Answering (Q&A) Assistant** built with **FastAPI**, **LangGraph**, **LangChain**, **PyMuPDF**, **Sentence-Transformers**, **ChromaDB**, and **Groq / Ollama / Grounded Fallback LLMs**.

It ingests multi-page PDF documents, answers user questions strictly from retrieved document context with clickable page-level citations, evaluates every response in real time across 5 quality metrics, persists multi-turn chat history, suggests contextual follow-up questions, and lets users dislike & auto-improve answers in-place.

---

## Key Features

- **Adaptive LangGraph + LangChain RAG Workflow (`StateGraph` + `MemorySaver`)**
  - Conditional routing for **conversational greetings / inventory**, **document scope conflicts**, **corrective document grading**, **strict `"Not found"` refusals**, and **follow-up question generation**.
  - Multi-turn **thread-scoped memory** and query contextualization (automatically carries over organization & policy topics across follow-up turns).
  - **Hybrid Vector + Keyword Retrieval & Adjacent Chunk Stitching** (`ChromaHybridRetriever`) to prevent mid-sentence rule cutoffs across chunk boundaries.
- **Strict Grounding & Anti-Hallucination**
  - Temperature `0.0` grounded prompting across **Groq / OpenAI-compatible Cloud APIs**, **local Ollama**, or the built-in **deterministic grounded extractive fallback** when external LLMs are offline.
  - Refuses out-of-domain or unanswerable questions cleanly with empty `"sources": []` and no hallucinated citations.
- **Real-Time 5-Metric RAG Evaluator (Every Generation)**
  - Evaluates every single response live on **Context Relevance**, **Groundedness**, **Faithfulness**, **Citation Accuracy**, and **Completeness**, producing a calibrated composite score, verdict (`High Confidence`, `Pass`, `Needs Review`, `Out-of-Domain Refusal`, `Scope Conflict`, `Conversational`), and diagnostic notes.
- **Interactive Web UI (`app/static/`)**
  - **Exact Page Citation Viewer:** Click any citation card (`↗ Open Page`) to view the exact cited PDF page rendered as a high-res PNG or inspect the full PDF inline.
  - **3 Follow-Up Questions:** Generated strictly on answered document queries (never on `"Not found"`, scope conflicts, or greetings).
  - **Persistent Conversation History:** Sidebar session list persisted in `data/conversations.json` with automatic document scope restoration.
  - **👍 Like & 👎 Dislike -> Auto-Improve (`POST /ask/improve`):** Disliking an answer opens one-click improvement options (*Auto-Improve Answer*, *Incomplete*, *Fix Citations*, *Re-focus*, or custom instruction) that re-retrieve deeper context (`top_k` expanded), regenerate a sharper answer, update citations/metrics, and save in-place.
  - **Voice Input:** Optional browser Speech-to-Text via the Web Speech API.

---

## Architecture Flow

```mermaid
flowchart TD
    subgraph INGESTION ["Document Ingestion Pipeline (Steps 2 - 7)"]
        A[PDF Upload] -->|Step 2| B[Document Registry: DOC001 ID]
        B -->|Step 3| C[PyMuPDF Page Extractor]
        C -->|Step 4| D[Text Cleaner: Whitespace & Header/Footer Removal]
        D -->|Step 5| E[LangChain RecursiveCharacterTextSplitter]
        E -->|Step 6| F[SentenceTransformers all-MiniLM-L6-v2]
        F -->|Step 7| G[(ChromaDB Persistent Store)]
    end

    subgraph GRAPH ["LangGraph Adaptive RAG StateGraph"]
        H[User Query + Session ID] --> I[contextualize_and_validate]
        I -->|Greeting / Inventory| J[handle_conversational]
        I -->|Scope Mismatch| K[handle_conflict]
        I -->|Policy Q&A| L[retrieve: ChromaHybridRetriever + Adjacent Chunks]
        G -.-> L
        L --> M[grade_documents]
        M -->|No Relevant Context| N[handle_empty: Not Found]
        M -->|Relevant Context| O[generate: LCEL Prompt + GroundedPolicyChatModel]
        J --> P[evaluate: 5-Metric RealTimeEvaluator]
        K --> P
        N --> P
        O --> P
        P -->|Answered with Sources| Q[suggest_followups: 3 Scoped Questions]
        P -->|Refusal / Conversational / Conflict| R[END]
        Q --> R
    end
```

---

## Tech Stack & Module Mapping

| Component | Technology / Library | Implementation File | Purpose |
| :--- | :--- | :--- | :--- |
| **Config & Env** | `pydantic-settings` | `app/config.py`, `.env.example` | Centralizes LLM, embedding, ChromaDB, chunking, and server settings. |
| **API Server** | `FastAPI`, `Uvicorn` | `app/main.py`, `app/schemas.py` | Exposes REST endpoints, static UI, Swagger (`/docs`), and Pydantic schemas. |
| **Ingestion & IDs** | `PyMuPDF` (`pymupdf`) | `app/services/document_registry.py`, `pdf_extractor.py`, `text_cleaner.py` | Assigns `DOC001` IDs, extracts 1-indexed pages, strips TOC dots & headers/footers. |
| **Chunking** | `langchain-text-splitters` | `app/services/chunker.py` | `RecursiveCharacterTextSplitter` (`chunk_size=600`, `chunk_overlap=120`) with page metadata. |
| **Embeddings** | `sentence-transformers` | `app/services/embeddings.py` | Generates 384-d vectors via `all-MiniLM-L6-v2` (or optional Ollama embeddings). |
| **Vector Store** | `chromadb`, `langchain` | `app/services/vector_store.py` | Persistent cosine ChromaDB (`document_qa_collection`) + `ChromaHybridRetriever(BaseRetriever)`. |
| **LLM Abstraction** | `langchain` | `app/services/lc_models.py` | `GroundedPolicyChatModel(BaseChatModel)`: Cloud API (Groq/OpenAI/xAI) -> Ollama -> Grounded Fallback. |
| **Orchestration** | `langgraph`, `langchain` | `app/services/graph_rag.py` | `StateGraph`, `MemorySaver`, LCEL chains, query rewriting, follow-ups, and `improve_answer()`. |
| **Grounding & Citations** | Python / Embeddings | `app/services/rag_engine.py` | Context formatting, refusal/hybrid reconciliation, extractive fallback, deduplicated `(doc, page)` citations. |
| **Live Evaluation** | Embeddings + Heuristics | `app/services/evaluator.py` | Real-time 5-metric scorer (`RealTimeEvaluator`) for every generated answer. |
| **Persistence** | Atomic JSON Stores | `app/services/conversation_store.py`, `feedback_store.py` | Persists multi-turn sessions (`conversations.json`) and feedback stats (`user_feedback.json`). |
| **Frontend UI** | Vanilla JS, HTML5, CSS3 | `app/static/index.html`, `app.js`, `style.css` | Chat workspace, PDF page modal, sidebar history, follow-up chips, and Dislike -> Auto-Improve UI. |

---

## Directory Structure

```text
Doc Assistant/
├── app/
│   ├── __init__.py
│   ├── config.py                   # Centralized settings & environment variables
│   ├── main.py                     # FastAPI endpoints & static frontend serving
│   ├── schemas.py                  # Pydantic v2 request/response models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── chunker.py              # LangChain RecursiveCharacterTextSplitter + metadata
│   │   ├── conversation_store.py   # Persistent multi-turn session store
│   │   ├── document_registry.py    # Sequential DOC001 ID assignment & file registry
│   │   ├── embeddings.py           # SentenceTransformer / Ollama embedding generator
│   │   ├── evaluator.py            # Universal real-time 5-metric RAG evaluator
│   │   ├── feedback_store.py       # Like / Dislike feedback persistence & stats
│   │   ├── graph_rag.py            # LangGraph StateGraph + LCEL orchestrator + improve_answer
│   │   ├── lc_models.py            # GroundedPolicyChatModel (Groq / Ollama / Fallback)
│   │   ├── pdf_extractor.py        # PyMuPDF page-by-page text extractor
│   │   ├── rag_engine.py           # Context formatting, citation extractor & fallback engine
│   │   ├── text_cleaner.py         # Whitespace, TOC dots & header/footer cleaner
│   │   └── vector_store.py         # ChromaDB + ChromaHybridRetriever + adjacent chunk stitching
│   └── static/
│       ├── index.html              # Web UI layout & modals
│       ├── app.js                  # Chat, history, PDF viewer, follow-ups & auto-improve logic
│       └── style.css               # Dark glassmorphism UI styling
├── data/
│   └── sample_pdfs/                # 3 real travel policy PDFs included for quick start
├── scripts/
│   ├── download_pdfs.py            # Downloads the 3 sample travel policy PDFs
│   └── seed_documents.py           # Indexes sample PDFs into ChromaDB
├── tests/
│   ├── test_api.py                 # 18 automated FastAPI, LangGraph & evaluator tests
│   ├── test_questions.json         # 16 benchmark questions across 5 categories
│   ├── evaluate_rag.py             # Automated benchmark evaluation runner
│   └── evaluation_report.md        # Generated evaluation audit report
├── postman_collection.json         # Pre-configured Postman API collection
├── pytest.ini                      # Pytest configuration
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── .gitignore                      # Excludes .env, runtime DB, uploads, logs & caches
└── README.md                       # Project documentation
```

---

## Sample Knowledge Base (Travel Policy PDFs)

Evaluated out-of-the-box on 3 real, multi-page travel policy documents in `data/sample_pdfs/`:

1. **`trinity_travel_policy.pdf`** (13 pages, 63 chunks) — Airfare advance booking (21 days), Premium Economy vs Business/First Class upgrades, 20% gratuity cap, travel advances, alcohol/federal grant restrictions.
2. **`us_ed_travel_handbook.pdf`** (66 pages, 324 chunks) — Department of Education Handbook OCFO-05, 35-mile local travel radius, compensatory travel time (26 pay period expiration), personal conversion cancellation liabilities.
3. **`chapel_hill_travel_policy.pdf`** (13 pages, 50 chunks) — Town of Chapel Hill travel procedures (Director of Business Management), GSA meal per diem, coach airfare rules, and expense submission timelines.

---

## Installation & Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/Nishchal-Jain/Doc-Assistant.git
cd Doc-Assistant
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)

Copy `.env.example` to `.env` and configure your preferred LLM backend:

```bash
cp .env.example .env
```

- **Option A — Cloud LLM (e.g., Groq, OpenAI, xAI Grok):** Set `OPENAI_API_BASE`, `OPENAI_API_KEY`, and `LLM_MODEL` in `.env`.
- **Option B — Local Ollama:** Leave `OPENAI_API_KEY` empty and run `ollama pull llama3 && ollama serve`.
- **Option C — Offline / No LLM:** Even with no Cloud key and Ollama offline, the built-in grounded deterministic fallback answers policy questions from retrieved chunks without crashing.

### 3. Seed Sample Documents into ChromaDB

```bash
python3 scripts/seed_documents.py
```

*(Or run `python3 scripts/download_pdfs.py` first if you want to re-fetch the sample PDFs from source.)*

### 4. Start the Server

```bash
python3 -m app.main
```

*(For auto-reload during development, run `UVICORN_RELOAD=true python3 -m app.main` or `uvicorn app.main:app --host 0.0.0.0 --port 8005 --reload`.)*

Open in your browser:
- **Web UI:** [http://localhost:8005/](http://localhost:8005/)
- **Swagger Docs:** [http://localhost:8005/docs](http://localhost:8005/docs)
- **ReDoc:** [http://localhost:8005/redoc](http://localhost:8005/redoc)
- **Health Check:** [http://localhost:8005/health](http://localhost:8005/health)

---

## API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive Web UI (`index.html`). |
| `GET` | `/health` | Reports ChromaDB vector count, active LLM provider, and embedding model. |
| `GET` | `/graph/architecture` | Returns the compiled LangGraph `StateGraph` Mermaid topology. |
| `POST` | `/documents/upload` | Uploads, extracts, cleans, chunks, embeds, and indexes a PDF. |
| `GET` | `/documents` | Lists all indexed documents (`document_id`, `filename`, `page_count`, `chunk_count`). |
| `DELETE` | `/documents/{document_id}` | Deletes a document from the registry, disk, and ChromaDB. |
| `GET` | `/documents/{document_id}/pdf` | Serves the PDF inline by document ID. |
| `GET` | `/documents/file/{filename}` | Serves the PDF inline by filename. |
| `GET` | `/documents/file/{filename}/page/{page_number}/image` | Renders an exact 1-indexed PDF page as a high-res PNG for citation preview. |
| `POST` | `/ask` | Runs the LangGraph RAG pipeline (`answer`, `sources`, `evaluation`, `follow_up_questions`, `session_id`, `response_type`). |
| `POST` | `/ask/improve` | Regenerates an improved answer with expanded retrieval (`top_k`) after a user Dislike/critique. |
| `POST` | `/feedback` | Records or toggles `like` / `dislike` feedback on a message. |
| `GET` | `/feedback/stats` | Returns total feedback counts and overall satisfaction rate. |
| `GET` | `/conversations` | Lists all saved conversation sessions ordered by most recent activity. |
| `GET` | `/conversations/{session_id}` | Returns complete turn history, citations, evaluations, and follow-ups for a session. |
| `DELETE` | `/conversations/{session_id}` | Deletes a saved conversation session. |

A ready-to-import Postman collection is also included at `postman_collection.json`.

---

## Testing & Automated RAG Evaluation

### Run Unit & API Integration Tests (`18` tests)

```bash
pytest tests/test_api.py -v
```

### Run the 16-Question RAG Benchmark Evaluation

```bash
python3 tests/evaluate_rag.py
```

Latest benchmark results recorded in `tests/evaluation_report.md`:

| Evaluation Metric | Score (%) | Benchmark Target | Status |
| :--- | :---: | :---: | :---: |
| **Context Relevance** | **100.0%** | >= 85.0% | ✅ Pass |
| **Answer Correctness** | **100.0%** | >= 85.0% | ✅ Pass |
| **Groundedness & Anti-Hallucination** | **100.0%** | >= 90.0% | ✅ Pass |
| **Citation Accuracy** | **96.3%** | >= 85.0% | ✅ Pass |
| **Universal Real-Time Evaluator (5-Metric Avg)** | **92.1%** | >= 85.0% | ✅ Pass |
| **Composite Overall Score** | **96.3%** | >= 85.0% | ✅ Pass |
