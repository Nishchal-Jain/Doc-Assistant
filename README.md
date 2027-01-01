# DocAssist AI — LangGraph + LangChain Document Q&A Assistant

A production-grade, end-to-end **Document Question & Answering (Q&A) Assistant** built with **FastAPI**, **LangGraph**, **LangChain**, **PyMuPDF**, **Sentence-Transformers**, **ChromaDB**, and **Groq / OpenAI-Compatible / Ollama / Grounded Extractive LLMs**.

It ingests multi-page PDF documents, answers user questions strictly from retrieved document context with clickable page-level citations, evaluates every generated response in real time across 5 quality dimensions, persists multi-turn chat history, suggests contextual follow-up questions, and lets users dislike and auto-improve answers in-place.

---

## Table of Contents

1. [Key Features](#key-features)
2. [Architecture & End-to-End Pipeline](#architecture--end-to-end-pipeline)
3. [LangChain & LangGraph Implementation](#langchain--langgraph-implementation)
4. [Chunking, Hybrid Retrieval & Chunk Stitching](#chunking-hybrid-retrieval--chunk-stitching)
5. [Real-Time 5-Metric RAG Evaluator](#real-time-5-metric-rag-evaluator)
6. [Tech Stack & Directory Structure](#tech-stack--directory-structure)
7. [Sample Knowledge Base](#sample-knowledge-base)
8. [Installation & Configuration](#installation--configuration)
9. [Running the Application](#running-the-application)
10. [API Reference & Usage Examples](#api-reference--usage-examples)
11. [Testing & Benchmark Evaluation](#testing--benchmark-evaluation)
12. [Troubleshooting & Operations](#troubleshooting--operations)

---

## Key Features

- **Adaptive LangGraph + LangChain RAG (`StateGraph` + `MemorySaver`)**
  - Conditional routing for **conversational greetings / inventory**, **document scope conflicts**, **corrective document grading**, **strict `"Not found"` refusals**, and **follow-up question generation**.
  - Thread-scoped multi-turn memory (`thread_id = session_id`) paired with deterministic + LLM query contextualization that carries over organization and policy topics across follow-up turns.
- **Strict Grounding & Zero-Hallucination Guardrails**
  - Deterministic `temperature=0.0` prompting across **Groq / OpenAI-compatible Cloud APIs**, **local Ollama**, or the built-in **grounded extractive fallback synthesizer** when external LLMs are offline.
  - Refuses out-of-domain or unanswerable queries cleanly with empty `"sources": []` and zero fabricated citations.
  - Hybrid response reconciliation (`reconcile_hybrid_response`) prevents contradictory `"Not found — ..."` prefixes from hiding verified policy citations when the model quotes real document rules.
- **Real-Time 5-Metric Evaluation (Every Generation)**
  - Evaluates every answer live on **Context Relevance**, **Groundedness**, **Faithfulness**, **Citation Accuracy**, and **Completeness**, returning a weighted composite score, verdict badge, and diagnostic explanation.
- **Market-Ready Web UI (`app/static/`)**
  - **Exact Page Citation Viewer:** Click any citation badge (`↗ Open Page`) to inspect the cited 1-indexed PDF page rendered as a crisp PNG or view the full PDF inline.
  - **3 Gated Follow-Up Questions:** Generated strictly on answered document turns (never on `"Not found"`, scope conflicts, or conversational turns) and scoped to the active policy.
  - **Persistent Conversation History:** Sidebar session list persisted atomically in `data/conversations.json` with automatic document scope restoration.
  - **👍 Like & 👎 Dislike -> Auto-Improve (`POST /ask/improve`):** Disliking an answer opens inline one-click improvement options (*Auto-Improve Answer*, *Incomplete*, *Fix Citations*, *Re-focus*, or a custom instruction) that expand retrieval depth (`top_k`), regenerate a sharper answer, recompute citations & metrics, and update the turn in-place.
  - **Voice Input & Document Scoping:** Supports browser Speech-to-Text (Web Speech API) and per-document search filtering.

---

## Architecture & End-to-End Pipeline

### 1. Document Ingestion Flow (`POST /documents/upload`)

1. **ID Assignment & Storage** (`app/services/document_registry.py`): Assigns sequential IDs (`DOC001`, `DOC002`, ...), saves the PDF to `data/uploads/`, and records metadata atomically in `data/documents_registry.json`.
2. **Page-Level Extraction** (`app/services/pdf_extractor.py`): Uses `PyMuPDF` (`pymupdf`) to extract raw text paired strictly with 1-indexed page numbers.
3. **Text Cleaning** (`app/services/text_cleaner.py`): Strips control characters and TOC leader dots (`......`), collapses whitespace, and detects/removes repetitive top/bottom page headers and footers.
4. **Recursive Chunking** (`app/services/chunker.py`): Splits each page via LangChain `RecursiveCharacterTextSplitter` (`chunk_size=600`, `chunk_overlap=120`) and attaches `document_id`, `filename`, `page_number`, and `chunk_id` (`DOC001_P4_C1`).
5. **Dense Embeddings & Vector Indexing** (`app/services/embeddings.py`, `app/services/vector_store.py`): Encodes chunks into 384-dimensional vectors with `all-MiniLM-L6-v2` and upserts them into persistent ChromaDB (`data/chroma_db/`, collection `document_qa_collection` with cosine space).

### 2. LangGraph Query & Generation Flow (`POST /ask`)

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

## LangChain & LangGraph Implementation

| Layer | Implementation | File | Responsibility |
| :--- | :--- | :--- | :--- |
| **Text Splitter** | `RecursiveCharacterTextSplitter` | `app/services/chunker.py` | Splits cleaned pages cleanly along paragraph/sentence boundaries (`["\n\n", "\n", ". ", " ", ""]`). |
| **Custom Retriever** | `ChromaHybridRetriever(BaseRetriever)` | `app/services/vector_store.py` | Returns `langchain_core.documents.Document` objects with cosine similarity, hybrid boosts, and continuation chunks. |
| **Custom Chat Model** | `GroundedPolicyChatModel(BaseChatModel)` | `app/services/lc_models.py` | Unified LangChain chat model routing: Cloud API (Groq / xAI / OpenAI) -> Ollama -> Grounded Extractive Fallback. |
| **LCEL Chains** | `ChatPromptTemplate \| model \| StrOutputParser()` | `app/services/graph_rag.py` | Powers history rewriting, conversational replies, grounded RAG synthesis, follow-up generation, and answer improvement. |
| **Stateful Workflow** | `StateGraph(RAGGraphState)` + `MemorySaver` | `app/services/graph_rag.py` | Coordinates 9 graph nodes, 3 conditional edges, and thread-scoped checkpoints (`thread_id = session_id`). |

### Graph Nodes & Conditional Edges (`app/services/graph_rag.py`)
1. `contextualize_and_validate`: Detects conversational intents (`greeting`, `thanks`, `identity`, `inventory`), blocks active document filter conflicts (`scope_conflict`), and rewrites follow-ups into self-contained queries using recent turn history.
2. `_route_after_validation`: Routes to `handle_conversational`, `handle_conflict`, or `retrieve`.
3. `retrieve` -> `grade_documents`: Fetches candidate chunks, penalizes Table-of-Contents noise, scores query term hits + cosine similarity, and keeps the top `k` chunks.
4. `_route_after_grading`: Branches to `handle_empty` if no chunks pass relevance grading, else `generate`.
5. `generate`: Runs the strict grounded LCEL prompt, reconciles hybrid refusal prefixes, and extracts deduplicated `(document, page)` citations.
6. `evaluate` -> `_route_after_evaluate`: Evaluates every response; triggers `suggest_followups` **only** when `response_type == "answer"` and `len(sources) > 0`.

---

## Chunking, Hybrid Retrieval & Chunk Stitching

- **Why `chunk_size=600`, `chunk_overlap=120`:** Travel policy PDFs pack dense clauses, dollar caps, and bullet exceptions into short sections. A 600-character window preserves tight semantic focus for `all-MiniLM-L6-v2` while 120 characters of overlap prevents losing context across splits.
- **Hybrid Scoring (`VectorStoreService.query_similar`):**
  - Computes true cosine similarity (`1.0 - distance`) from ChromaDB's cosine distance.
  - Dynamically isolates or boosts the targeted organization (`trinity`, `chapel`, `us_ed`) when explicitly named in the query or carried over from history.
  - Applies synonym expansion (e.g., `airfare`, `upgrade`/`seat`, `gratuity`/`tip`, `cancellation`, `advance`, `baggage`, `receipt`) and penalizes Table-of-Contents chunks (`"table of contents"` or `...` leader lines).
- **Adjacent Chunk Stitching (`get_adjacent_chunks`):** If a top retrieved chunk ends mid-sentence (no terminal `.`, `!`, `?`), the retriever automatically pulls `DOCxxx_Py_C{n+1}` from ChromaDB so multi-part clauses (such as seat-class lists spanning chunks) are never cut off.

---

## Real-Time 5-Metric RAG Evaluator

Every generation runs through `RealTimeEvaluator.evaluate()` (`app/services/evaluator.py`):

| Metric | Weight | What It Measures |
| :--- | :---: | :--- |
| **Context Relevance** | `25%` | Calibrated blend of weighted top-3 vector cosine similarities (`55%`) and normalized query stem coverage (`45%`), penalizing missing specific subject terms. |
| **Groundedness** | `30%` | Sentence-by-sentence semantic similarity (`55%`) + lexical overlap (`45%`) against retrieved chunks, penalizing unverified numbers (`-0.25` each). |
| **Faithfulness** | `20%` | Sentence-level semantic entailment (`40%`) + numeric/currency/percentage fidelity (`35%`) + named-entity fidelity (`25%`). |
| **Citation Accuracy** | `15%` | Verifies every cited `(document, page)` exists in retrieved chunks and shares concepts with the answer; penalizes factual answers missing citations (`0.45`). |
| **Completeness** | `10%` | Question-to-answer semantic relevance (`40%`) + query sub-intent coverage (`35%`) + informative depth (`25%`). |

### Verdicts
- **`High Confidence`**: `composite >= 0.88`, `groundedness >= 0.80`, `faithfulness >= 0.80`, and `context_relevance >= 0.35`.
- **`Pass`**: `composite >= 0.72`, `groundedness >= 0.65`, and `context_relevance >= 0.35`.
- **`Needs Review`**: Low relevance (`< 0.35`), low groundedness, or potential unverified numeric tokens.
- **`Out-of-Domain Refusal`**: Properly refused unanswerable query with empty `"sources": []` (scored on refusal cleanliness: `40%` groundedness + `30%` faithfulness + `20%` citation accuracy + `10%` completeness).
- **`Scope Conflict`**: Query targeted an organization outside the selected document filter.
- **`Conversational`**: Greetings, thanks, identity, or document inventory responses.

---

## Tech Stack & Directory Structure

```text
Doc Assistant/
├── app/
│   ├── __init__.py
│   ├── config.py                   # Centralized Pydantic Settings & env defaults
│   ├── main.py                     # FastAPI endpoints, PDF rendering & static UI serving
│   ├── schemas.py                  # Pydantic v2 request/response schemas
│   ├── services/
│   │   ├── __init__.py
│   │   ├── chunker.py              # LangChain RecursiveCharacterTextSplitter + metadata
│   │   ├── conversation_store.py   # Atomic JSON store for persistent chat sessions
│   │   ├── document_registry.py    # Sequential DOC001 ID assignment & PDF registry
│   │   ├── embeddings.py           # SentenceTransformers / Ollama embedding generator
│   │   ├── evaluator.py            # Universal real-time 5-metric RAG evaluator
│   │   ├── feedback_store.py       # Like / Dislike feedback store & satisfaction stats
│   │   ├── graph_rag.py            # LangGraph StateGraph + LCEL chains + improve_answer
│   │   ├── lc_models.py            # GroundedPolicyChatModel (Cloud / Ollama / Fallback)
│   │   ├── pdf_extractor.py        # PyMuPDF 1-indexed page text extractor
│   │   ├── rag_engine.py           # Context formatter, hybrid reconciler, citation & fallback engine
│   │   ├── text_cleaner.py         # Whitespace, TOC dots & repetitive header/footer cleaner
│   │   └── vector_store.py         # ChromaDB + ChromaHybridRetriever + adjacent chunk stitching
│   └── static/
│       ├── index.html              # Web UI layout, Upload Modal & PDF Page Viewer Modal
│       ├── app.js                  # Chat, history, citations, follow-ups & Dislike Auto-Improve UI
│       └── style.css               # Dark glassmorphism styling
├── data/
│   └── sample_pdfs/                # 3 real travel policy PDFs included for quick start
├── scripts/
│   ├── download_pdfs.py            # Downloads the 3 sample travel policy PDFs
│   └── seed_documents.py           # Ingests and indexes sample PDFs into ChromaDB
├── tests/
│   ├── test_api.py                 # 18 automated FastAPI, LangGraph & evaluator tests
│   ├── test_questions.json         # 16 benchmark questions across 5 categories
│   ├── evaluate_rag.py             # Automated benchmark evaluation runner
│   └── evaluation_report.md        # Generated evaluation audit report
├── postman_collection.json         # Pre-configured Postman collection
├── pytest.ini                      # Pytest configuration
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
├── .gitignore                      # Excludes .env, runtime ChromaDB, uploads, logs & caches
└── README.md                       # Complete project documentation
```

---

## Sample Knowledge Base

Evaluated out-of-the-box on 3 real multi-page travel policy PDFs in `data/sample_pdfs/`:

1. **`trinity_travel_policy.pdf`** (13 pages, 63 chunks) — Commercial airfare 21-day advance booking, Premium Economy vs Business/First Class upgrades, 20% gratuity cap, travel advance rules, alcohol/federal grant restrictions.
2. **`us_ed_travel_handbook.pdf`** (66 pages, 324 chunks) — Department of Education Handbook OCFO-05, 35-mile local travel radius requiring Travel Authorization, compensatory travel time (26 pay period forfeiture), personal conversion cancellation liabilities.
3. **`chapel_hill_travel_policy.pdf`** (13 pages, 50 chunks) — Town of Chapel Hill travel procedures (Director of Business Management), GSA meal per diem, coach airfare requirement, and expense submission timelines.

---

## Installation & Configuration

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/Nishchal-Jain/Doc-Assistant.git
cd Doc-Assistant
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)

```bash
cp .env.example .env
```

#### Environment Variables Reference

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OPENAI_API_BASE` | `None` | OpenAI-compatible Cloud API base URL (e.g., `https://api.groq.com/openai/v1`, `https://api.x.ai/v1`). |
| `OPENAI_API_KEY` | `None` | Secret API key for Cloud LLM inference (kept in `.env`, never committed). |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server URL when Cloud API is not configured. |
| `LLM_MODEL` | `llama3` | Active chat model name (automatically maps `llama3` -> `qwen/qwen3.8-27b` on Groq if unmodified). |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature (`0.0` for deterministic grounded answers). |
| `EMBEDDING_PROVIDER` | `sentence-transformers` | `'sentence-transformers'` (local) or `'ollama'`. |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Dense embedding model name. |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | Persistent ChromaDB directory. |
| `CHROMA_COLLECTION_NAME` | `document_qa_collection` | ChromaDB collection name. |
| `CHUNK_SIZE` | `600` | Maximum characters per chunk. |
| `CHUNK_OVERLAP` | `120` | Overlap characters between adjacent chunks. |
| `HOST` | `0.0.0.0` | FastAPI bind host. |
| `PORT` | `8005` | FastAPI listen port. |
| `UVICORN_RELOAD` | `false` | Set `true` when running `python3 -m app.main` if you want file-watch hot reload. |

### 3. Seed Sample Documents into ChromaDB

```bash
python3 scripts/seed_documents.py
```

*(If you want to re-download the sample PDFs first, run `python3 scripts/download_pdfs.py`.)*

---

## Running the Application

Start the FastAPI server:

```bash
python3 -m app.main
```

Or with hot-reload during active development:

```bash
UVICORN_RELOAD=true python3 -m app.main
```

Access the application:
- **Web UI:** [http://localhost:8005/](http://localhost:8005/)
- **Swagger UI:** [http://localhost:8005/docs](http://localhost:8005/docs)
- **ReDoc:** [http://localhost:8005/redoc](http://localhost:8005/redoc)
- **Health Check:** [http://localhost:8005/health](http://localhost:8005/health)

---

## API Reference & Usage Examples

### Endpoints Summary

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive Web UI (`index.html`). |
| `GET` | `/api` | Returns service metadata and endpoint directory. |
| `GET` | `/health` | Reports ChromaDB vector count, active LLM provider, and embedding model. |
| `GET` | `/graph/architecture` | Returns the compiled LangGraph `StateGraph` Mermaid diagram. |
| `POST` | `/documents/upload` | Uploads, extracts, cleans, chunks, embeds, and indexes a PDF. |
| `GET` | `/documents` | Lists all indexed documents (`document_id`, `filename`, `page_count`, `chunk_count`). |
| `DELETE` | `/documents/{document_id}` | Deletes a document from registry, disk, and ChromaDB. |
| `GET` | `/documents/{document_id}/pdf` | Serves the PDF inline by document ID. |
| `GET` | `/documents/file/{filename}` | Serves the PDF inline by filename. |
| `GET` | `/documents/file/{filename}/page/{page_number}/image` | Renders a 1-indexed PDF page as a 150-DPI PNG image. |
| `POST` | `/ask` | Runs the LangGraph RAG pipeline with history, citations, evaluation, and follow-ups. |
| `POST` | `/ask/improve` | Regenerates an improved answer with deeper retrieval after a user Dislike. |
| `POST` | `/feedback` | Records or updates `like` / `dislike` feedback on a message. |
| `GET` | `/feedback/stats` | Returns total feedback counts and overall satisfaction percentage. |
| `GET` | `/conversations` | Lists saved conversation sessions ordered by most recently updated. |
| `GET` | `/conversations/{session_id}` | Returns full turn history, sources, evaluations, and follow-ups. |
| `DELETE` | `/conversations/{session_id}` | Deletes a persisted conversation session. |

### Example Requests & Responses

#### 1. Upload a PDF (`POST /documents/upload`)
```bash
curl -X POST "http://localhost:8005/documents/upload" \
  -F "file=@data/sample_pdfs/trinity_travel_policy.pdf"
```
```json
{
  "message": "Document uploaded successfully",
  "document_id": "DOC001",
  "filename": "trinity_travel_policy.pdf",
  "display_text": "Document uploaded successfully\nDocument ID: DOC001\nFilename: trinity_travel_policy.pdf\nPages: 13\nChunks Indexed: 63"
}
```

#### 2. Ask a Policy Question (`POST /ask`)
```bash
curl -X POST "http://localhost:8005/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How many days in advance must commercial airfare tickets be purchased according to Trinity travel policy?",
    "top_k": 5
  }'
```
```json
{
  "answer": "According to Trinity travel policy, commercial airline tickets should be purchased at least 21 days prior to departure in order to receive favorable rates. Travelers must book the most economical coach or economy class fare.",
  "sources": [
    { "document": "trinity_travel_policy.pdf", "page": 4 },
    { "document": "trinity_travel_policy.pdf", "page": 6 }
  ],
  "evaluation": {
    "context_relevance": 1.0,
    "groundedness": 1.0,
    "citation_accuracy": 1.0,
    "completeness": 1.0,
    "faithfulness": 0.94,
    "composite_score": 0.99,
    "verdict": "High Confidence",
    "evaluation_notes": "Verified 2 claim(s) across 2 cited page(s) with 100% groundedness and 94% entailment fidelity."
  },
  "follow_up_questions": [
    "Are there any documented exceptions for business or premium class airfare under Trinity policy?",
    "What receipts or itinerary documents are required for airfare reimbursement under Trinity policy?",
    "Who bears the cost if a traveler upgrades or changes a flight for personal reasons under Trinity policy?"
  ],
  "session_id": "conv_a1b2c3d4e5f6",
  "message_id": "msg_1234567890",
  "standalone_question": null,
  "response_type": "answer",
  "improved": false
}
```

#### 3. Auto-Improve a Disliked Answer (`POST /ask/improve`)
```bash
curl -X POST "http://localhost:8005/ask/improve" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is Trinity'\''s airfare and baggage policy?",
    "previous_answer": "Tickets should be purchased at least 21 days prior.",
    "reason": "Incomplete answer — include all missing rules, dollar limits, and exceptions",
    "top_k": 8,
    "session_id": "conv_a1b2c3d4e5f6",
    "message_id": "msg_1234567890"
  }'
```

#### 4. Out-of-Document Question (`POST /ask`)
```json
{
  "answer": "Not found — the requested information is not available in the provided documents.",
  "sources": [],
  "follow_up_questions": [],
  "response_type": "not_found"
}
```

A pre-configured Postman Collection is also available at `postman_collection.json`.

---

## Testing & Benchmark Evaluation

### Run Unit & API Integration Tests (`18` tests)

```bash
pytest tests/test_api.py -v
```

Covers document listing, upload validation, PDF & PNG page rendering, out-of-domain refusals, multi-turn history carryover, conversational vs RAG isolation, follow-up citation preservation, hybrid response reconciliation, feedback toggling, `POST /ask/improve` persistence, and real-time hallucination catching.

### Run Automated 16-Question RAG Benchmark

```bash
python3 tests/evaluate_rag.py
```

#### Aggregate Results (`tests/evaluation_report.md`)

| Evaluation Metric | Score (%) | Benchmark Target | Status |
| :--- | :---: | :---: | :---: |
| **Context Relevance** | **100.0%** | >= 85.0% | ✅ Pass |
| **Answer Correctness** | **100.0%** | >= 85.0% | ✅ Pass |
| **Groundedness & Anti-Hallucination** | **100.0%** | >= 90.0% | ✅ Pass |
| **Citation Accuracy** | **96.3%** | >= 85.0% | ✅ Pass |
| **Universal Real-Time Evaluator (5-Metric Avg)** | **92.1%** | >= 85.0% | ✅ Pass |
| **Composite Overall Score** | **96.3%** | >= 85.0% | ✅ Pass |

#### Category Breakdown (16 Benchmark Questions)

| Category | Questions | Avg Relevance | Avg Correctness | Avg Groundedness | Avg Citations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Directly answered by the document | 4 | 100.0% | 100.0% | 100.0% | 100.0% |
| Multi-section synthesis | 3 | 100.0% | 100.0% | 100.0% | 100.0% |
| Outside the document (Anti-Hallucination) | 3 | 100.0% | 100.0% | 100.0% | 100.0% |
| Ambiguous / cross-document queries | 3 | 100.0% | 100.0% | 100.0% | 86.7% |
| Incorrect / false-premise questions | 3 | 100.0% | 100.0% | 100.0% | 93.3% |

---

## Troubleshooting & Operations

- **First-Time Embedding Model Load:** `EmbeddingService` checks the local HuggingFace cache first (`local_files_only=True`) for fast offline startup and falls back to downloading `all-MiniLM-L6-v2` automatically if not yet cached.
- **Re-Seeding ChromaDB from Scratch:** If you replace PDFs or change `CHUNK_SIZE` / `CHUNK_OVERLAP`, delete `data/chroma_db/` and `data/documents_registry.json` and re-run `python3 scripts/seed_documents.py`.
- **macOS Shutdown Semaphore Warning:** `TOKENIZERS_PARALLELISM=false` is enforced in `app/config.py` and `UVICORN_RELOAD` defaults to `false` in `app/main.py` to prevent multiprocessing semaphore leak warnings on `Ctrl+C`.
- **Offline Mode Behavior:** If `OPENAI_API_KEY` is unset (or network access is blocked) and Ollama is stopped, `/health` reports `degraded` (`Grounded Extractive Engine`) while all endpoints, citations, follow-ups, and evaluations continue operating deterministically.
