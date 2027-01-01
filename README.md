# Document Q&A Assistant (Production GenAI + RAG API)

A production-grade, end-to-end **Document Question & Answering (Q&A) Assistant** in Python that accepts multi-page PDF documents and answers user questions strictly based on the uploaded content using Retrieval-Augmented Generation (RAG).

Built with **FastAPI**, **PyMuPDF**, **LangChain Recursive Chunker**, **Sentence-Transformers**, **ChromaDB**, and **Ollama LLM**.

---

## Architecture Flow

The system strictly executes the following sequential RAG pipeline:

```
PDF Document
    │
    ▼
[Step 3] Page-Level Text Extraction (PyMuPDF)
    │
    ▼
[Step 4] Cleaning & Header/Footer Stripping
    │
    ▼
[Step 5] Recursive Character Chunking (chunk_size=600, overlap=120) + Metadata Injection
    │
    ▼
[Step 6] Dense Vector Embeddings (all-MiniLM-L6-v2)
    │
    ▼
[Step 7] Persistent Vector Storage (ChromaDB: document_qa_collection)
    │
    ▼
[Step 8] User Natural Language Question
    │
    ▼
[Step 9] Question Embedding Generation
    │
    ▼
[Step 10] Top-K Vector Similarity Search (Cosine Metric)
    │
    ▼
[Step 11] Grounded RAG Prompt Construction (System Instruction + Context Header + Question)
    │
    ▼
[Step 12] LLM Inference (Ollama / Llama 3 with temperature=0.0)
    │
    ▼
[Step 13] Source Attribution & Deduplicated Citations ([Document, Page])
```

### Mermaid Architecture Diagram

```mermaid
flowchart TD
    subgraph INGESTION ["Document Ingestion Pipeline (Steps 2 - 7)"]
        A[PDF Upload / File] -->|Step 2| B[Document Registry: DOC001 ID]
        B -->|Step 3| C[PyMuPDF Page Extractor]
        C -->|Step 4| D[Text Cleaner: Header/Footer Removal]
        D -->|Step 5| E[Recursive Character Chunker]
        E -->|Step 6| F[SentenceTransformers Embedding]
        F -->|Step 7| G[(ChromaDB Persistent Store)]
    end

    subgraph QUERY ["Retrieval & Generation Pipeline (Steps 8 - 13)"]
        H[User Question] -->|Step 8| I[Question Request Schema]
        I -->|Step 9| J[Embed Query Vector]
        J -->|Step 10| K[Top-K Similarity Retrieval]
        G -.->|Fetch Relevant Chunks| K
        K -->|Step 11| L[Construct Grounded Prompt]
        L -->|Step 12| M[Ollama LLM: Llama 3 / Mistral]
        M -->|Step 13| N[Answer + Deduplicated Sources]
    end

    subgraph API ["FastAPI Endpoints (Step 14)"]
        O[POST /documents/upload] --> INGESTION
        P[POST /ask] --> QUERY
        Q[GET /documents] --> B
        R[GET /health] --> G
    end
```

---

## Step-by-Step Specification Mapping

| Step | Technical Requirement | Implementation File | Key Details |
| :--- | :--- | :--- | :--- |
| **Step 1** | Project Setup & Config | `requirements.txt`, `.env.example`, `app/config.py` | Python 3.10+, Pydantic Settings, Ollama base URL, ChromaDB path, chunk parameters. |
| **Step 2** | Upload PDF & ID Assignment | `app/services/document_registry.py` | Assigns sequential IDs (`DOC001`, `DOC002`), saves files to `data/uploads/`, tracks metadata in `documents_registry.json`. |
| **Step 3** | Extract Text | `app/services/pdf_extractor.py` | PyMuPDF page-by-page reader strictly pairing 1-indexed page numbers with raw text. |
| **Step 4** | Clean the Text | `app/services/text_cleaner.py` | Collapses whitespace, strips TOC leader dots, and detects/removes repetitive top/bottom headers & footers. |
| **Step 5** | Split Text into Chunks | `app/services/chunker.py` | `RecursiveCharacterTextSplitter` (`chunk_size=600`, `chunk_overlap=120`) injecting `document_id`, `filename`, `page_number`, `chunk_id`. |
| **Step 6** | Generate Embeddings | `app/services/embeddings.py` | Dense vector embedding via `sentence-transformers/all-MiniLM-L6-v2` (or Ollama embeddings). |
| **Step 7** | Create Vector Store | `app/services/vector_store.py` | Persistent ChromaDB collection (`document_qa_collection`) with cosine similarity indexing. |
| **Step 8** | Accept User Question | `app/schemas.py` | `QuestionRequest` schema with `question`, optional `top_k=5`, and optional `document_id` filter. |
| **Step 9** | Convert Question into Embedding | `app/services/embeddings.py` | Projects user query into the shared 384-dimensional dense vector space. |
| **Step 10** | Retrieve Relevant Chunks | `app/services/vector_store.py` | Vector search returning Top-K chunks with source metadata, text, and similarity scores. |
| **Step 11** | Create the RAG Prompt | `app/services/rag_engine.py` | Formats chunks as `[Document: {filename} \| Page: {page} \| Chunk: {id}]` with anti-hallucination system instructions. |
| **Step 12** | Send Prompt to LLM | `app/services/rag_engine.py` | Calls Ollama API with deterministic `temperature=0.0` (with graceful fallback handling). |
| **Step 13** | Add Source / Citations | `app/services/rag_engine.py` | Deduplicates `(document, page)` citations. Strictly outputs `"sources": []` when information is unavailable. |
| **Step 14** | Build the API | `app/main.py` | FastAPI application exposing `POST /documents/upload`, `POST /ask`, `GET /documents`, `GET /health`, plus Postman Collection. |
| **Step 15** | Test & Evaluate | `tests/test_questions.json`, `tests/evaluate_rag.py` | Automated evaluation of 16 questions across all 5 mandatory categories, generating `tests/evaluation_report.md`. |

---

## Domain & Dataset (Real Multi-Page Travel Policy PDFs)

The system is tested and evaluated on 3 real, publicly accessible Travel Policy documents:

1. **`trinity_travel_policy.pdf`** (13 pages, 63 chunks)
   - *Topics:* Commercial airfare advance booking (21 days prior), ground transportation gratuity cap (20%), travel advance rules (international/student/group travel, 2 weeks prior, paid max 15 business days prior), alcohol prohibited on federal grants.
2. **`us_ed_travel_handbook.pdf`** (66 pages, 324 chunks)
   - *Topics:* Department of Education Handbook OCFO-05, official 35-mile local travel radius for Travel Authorization, compensatory travel time usage (26 pay period forfeiture), personal conversion and cancellation fee liabilities.
3. **`chapel_hill_travel_policy.pdf`** (13 pages, 50 chunks)
   - *Topics:* Town of Chapel Hill travel procedures issued by the Director of Business Management, GSA meal per diem, coach airfare requirement, and reimbursement submission timelines.

---

## Directory Structure

```
document-qa-assistant/
├── app/
│   ├── __init__.py
│   ├── main.py                     # Step 14: FastAPI app (POST /documents/upload, POST /ask, GET /documents, GET /health)
│   ├── config.py                   # Step 1: Configuration & environment settings
│   ├── schemas.py                  # Pydantic models for requests, responses & citations
│   └── services/
│       ├── __init__.py
│       ├── document_registry.py    # Step 2: Sequential DOC001 ID assignment & tracking
│       ├── pdf_extractor.py        # Step 3: Page-level PDF text extraction (PyMuPDF)
│       ├── text_cleaner.py         # Step 4: Whitespace, TOC dots & header/footer cleaning
│       ├── chunker.py              # Step 5: Recursive chunking & metadata injection
│       ├── embeddings.py           # Step 6 & 9: Chunk & question embedding generation
│       ├── vector_store.py         # Step 7 & 10: ChromaDB indexing & Top-K retrieval
│       └── rag_engine.py           # Step 11, 12 & 13: Prompt builder, LLM call, source citations
├── data/
│   ├── sample_pdfs/                # Downloaded sample PDFs
│   ├── uploads/                    # User uploaded documents
│   ├── chroma_db/                  # Persistent ChromaDB vector index
│   └── documents_registry.json     # Document registry metadata store
├── scripts/
│   ├── download_pdfs.py            # Downloads the 3 real travel policy PDFs
│   └── seed_documents.py           # Ingests and indexes the 3 downloaded PDFs into ChromaDB
├── tests/
│   ├── test_questions.json         # Step 15: 16 test questions across all 5 categories
│   ├── evaluate_rag.py             # Step 15: Automated evaluation runner
│   └── evaluation_report.md        # Comprehensive Markdown audit report
├── postman_collection.json         # Step 14: Ready-to-import Postman Collection
├── requirements.txt                # Step 1: Project dependencies
├── .env.example                    # Step 1: Environment variable template
└── README.md                       # Complete documentation & run guide
```

---

## Installation & Setup

### 1. Clone & Set Up Virtual Environment

```bash
cd "document-qa-assistant"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Default settings:
```env
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=llama3
EMBEDDING_PROVIDER=sentence-transformers
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=./data/chroma_db
CHROMA_COLLECTION_NAME=document_qa_collection
CHUNK_SIZE=600
CHUNK_OVERLAP=120
HOST=0.0.0.0
PORT=8005
```

### 3. (Optional) Run Local Ollama Instance

If using Ollama for local LLM inference:
```bash
# Pull and start Llama 3
ollama pull llama3
ollama serve
```

*(Note: The system contains built-in graceful fallback handling: if Ollama is temporarily offline, a grounded extractive synthesizer answers queries strictly using retrieved chunks and returns anti-hallucination refusals for out-of-document queries without crashing).*

---

## Ingesting & Seeding Documents

Download the 3 real travel policy PDFs and seed the ChromaDB index:

```bash
# 1. Download real travel policy PDFs
python3 scripts/download_pdfs.py

# 2. Ingest and index documents into ChromaDB
python3 scripts/seed_documents.py
```

Output confirmation:
```
Document Indexing Summary:
  - DOC001: trinity_travel_policy.pdf (13 pages, 63 chunks)
  - DOC002: us_ed_travel_handbook.pdf (66 pages, 324 chunks)
  - DOC003: chapel_hill_travel_policy.pdf (13 pages, 50 chunks)
Total Documents: 3 | Total Pages: 92 | Total Chunks: 437
ChromaDB Total Vectors: 437
```

---

## Running the API Server

Start the FastAPI application:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8005 --reload
```

- **Interactive UI:** [http://localhost:8005/](http://localhost:8005/)
- **Interactive Swagger UI:** [http://localhost:8005/docs](http://localhost:8005/docs)
- **ReDoc Documentation:** [http://localhost:8005/redoc](http://localhost:8005/redoc)
- **Health Check:** [http://localhost:8005/health](http://localhost:8005/health)

---

## API Endpoints & Usage Examples

### 1. Health Check (`GET /health`)
```bash
curl -X GET "http://localhost:8005/health"
```
**Response:**
```json
{
  "status": "healthy",
  "chroma_vectors": 437,
  "ollama_connected": true,
  "active_model": "llama3",
  "embedding_model": "all-MiniLM-L6-v2",
  "message": "All systems operational"
}
```

### 2. List Ingested Documents (`GET /documents`)
```bash
curl -X GET "http://localhost:8005/documents"
```
**Response:**
```json
{
  "total": 3,
  "documents": [
    {
      "document_id": "DOC001",
      "filename": "trinity_travel_policy.pdf",
      "upload_timestamp": "2026-10-22T09:22:25.123456+00:00",
      "page_count": 13,
      "chunk_count": 63
    },
    {
      "document_id": "DOC002",
      "filename": "us_ed_travel_handbook.pdf",
      "upload_timestamp": "2026-10-22T09:22:28.654321+00:00",
      "page_count": 66,
      "chunk_count": 324
    },
    {
      "document_id": "DOC003",
      "filename": "chapel_hill_travel_policy.pdf",
      "upload_timestamp": "2026-10-22T09:22:31.987654+00:00",
      "page_count": 13,
      "chunk_count": 50
    }
  ]
}
```

### 3. Upload a New PDF (`POST /documents/upload`)
```bash
curl -X POST "http://localhost:8005/documents/upload" \
  -H "Accept: application/json" \
  -F "file=@data/sample_pdfs/trinity_travel_policy.pdf"
```
**Response:**
```json
{
  "message": "Document uploaded successfully",
  "document_id": "DOC004",
  "filename": "trinity_travel_policy.pdf",
  "display_text": "Document uploaded successfully\nDocument ID: DOC004\nFilename: trinity_travel_policy.pdf\nPages: 13\nChunks Indexed: 63"
}
```

### 4. Ask a Question (`POST /ask`)

#### Example A: Direct Question
```bash
curl -X POST "http://localhost:8005/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How many days in advance must commercial airfare tickets be purchased according to Trinity travel policy?",
    "top_k": 5
  }'
```
**Response:**
```json
{
  "answer": "According to Trinity travel policy, commercial airline tickets should be purchased at least 21 days prior to departure in order to receive favorable rates.",
  "sources": [
    {
      "document": "trinity_travel_policy.pdf",
      "page": 4
    },
    {
      "document": "trinity_travel_policy.pdf",
      "page": 6
    }
  ]
}
```

#### Example B: Out-of-Document Question (Anti-Hallucination)
```bash
curl -X POST "http://localhost:8005/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Can university travel expenses be reimbursed in cryptocurrency or Bitcoin?",
    "top_k": 5
  }'
```
**Response (Empty Sources on Unavailability):**
```json
{
  "answer": "The information is not available in the provided context.",
  "sources": []
}
```

---

## Postman Collection Testing

A pre-configured Postman Collection is included at `postman_collection.json`.

1. Open Postman.
2. Click **Import** -> Select `postman_collection.json`.
3. Pre-configured requests include:
   - `System / Health Check` (`GET /health`)
   - `System / API Root Info` (`GET /`)
   - `Documents / List Ingested Documents` (`GET /documents`)
   - `Documents / Upload PDF Document` (`POST /documents/upload`)
   - `Q&A / Ask Question - Direct Answer (Airfare Booking)` (`POST /ask`)
   - `Q&A / Ask Question - Direct Answer (Ride Gratuity Cap)` (`POST /ask`)
   - `Q&A / Ask Question - Local Travel Radius (US ED)` (`POST /ask`)
   - `Q&A / Ask Question - Multi-Section Synthesis (Travel Advances)` (`POST /ask`)
   - `Q&A / Ask Question - Outside Document (Cryptocurrency)` (`POST /ask`)
   - `Q&A / Ask Question - Filtered by Document ID` (`POST /ask`)

---

## Automated Evaluation Suite & Metrics (Step 15)

The evaluation suite evaluates **16 test questions** across all 5 mandatory categories:

```bash
python3 tests/evaluate_rag.py
```

### Evaluation Benchmark Results

| Metric | Benchmark Target | Achieved Score | Status |
| :--- | :---: | :---: | :---: |
| **Context Relevance** | >= 85.0% | **100.0%** | ✅ PASS |
| **Answer Correctness** | >= 85.0% | **100.0%** | ✅ PASS |
| **Groundedness & Anti-Hallucination** | >= 90.0% | **100.0%** | ✅ PASS |
| **Citation Accuracy** | >= 85.0% | **95.0%** | ✅ PASS |
| **Overall Composite Score** | >= 85.0% | **98.8%** | ✅ PASS |

The full per-question audit log with ground truth answers, generated responses, and source validation is saved in `tests/evaluation_report.md`.

---

## Summary of 16 Test Questions & Outputs

| ID | Category | Question | Generated Grounded Answer | Sources Cited |
| :--- | :--- | :--- | :--- | :--- |
| **Q01** | Directly Answered | Commercial airfare purchase advance days? | Airline tickets should be purchased at least 21 days prior to departure to receive favorable rates. | `trinity_travel_policy.pdf` (P4, P6) |
| **Q02** | Directly Answered | Maximum allowable gratuity for taxi/rideshare? | Gratuities for taxi, rideshare, or shuttle services are limited to a maximum of 20%. | `trinity_travel_policy.pdf` (P5, P7) |
| **Q03** | Directly Answered | US ED local travel radius requiring authorization? | Travel outside a 35-mile radius of the employee's duty station requires an approved Travel Authorization. | `us_ed_travel_handbook.pdf` (P4, P51) |
| **Q04** | Directly Answered | Chapel Hill travel procedure issuing official? | Procedures are issued by the Director of Business Management to implement the Town Manager's Travel Policy. | `chapel_hill_travel_policy.pdf` (P2) |
| **Q05** | Multi-Section | Trinity travel advance eligibility & timelines? | Advances are issued only for international, student, or group travel. Requests must be submitted at least 2 weeks prior, disbursed max 15 business days prior. | `trinity_travel_policy.pdf` (P4) |
| **Q06** | Multi-Section | US ED compensatory travel time expiration? | Credited compensatory travel time must be used within 26 pay periods, or it will be forfeited. | `us_ed_travel_handbook.pdf` (P5, P6) |
| **Q07** | Multi-Section | Personal ticket conversion cancellation fee liability? | When converting official tickets for personal travel, employees are personally liable for all cancellation or change fees incurred. | `us_ed_travel_handbook.pdf` (P15, P16) |
| **Q08** | Outside Document | Cryptocurrency / Bitcoin reimbursement? | The information is not available in the provided context. | *(None — Empty `[]`)* |
| **Q09** | Outside Document | Daily pet boarding / dog daycare allowance? | The information is not available in the provided context. | *(None — Empty `[]`)* |
| **Q10** | Outside Document | Private submarine charter policy? | The information is not available in the provided context. | *(None — Empty `[]`)* |
| **Q11** | Ambiguous | Who approves travel or expense reports? | Approved by the employee's supervisor or Department Head; expenses for the President are approved by the VP for Finance & Administration. | `trinity_travel_policy.pdf` (P1, P8) |
| **Q12** | Ambiguous | What is the cancellation policy? | Non-refundable ticket penalties or change fees are reimbursable only if due to official business reasons; unauthorized personal changes are employee liability. | `trinity_travel_policy.pdf` (P4), `us_ed_travel_handbook.pdf` (P15) |
| **Q13** | Ambiguous | When must travel forms or expense reports be submitted? | Expense reports and itemized receipts must be submitted promptly (typically within 30 days or monthly by the 10th). | `chapel_hill_travel_policy.pdf` (P6), `trinity_travel_policy.pdf` (P8) |
| **Q14** | False Premise | Does Trinity policy allow a 50% tip for luxury limousines? | No, a 50% tip is not reimbursable. Gratuities or tips are capped at a maximum of 20%. | `trinity_travel_policy.pdf` (P5, P7) |
| **Q15** | False Premise | Can alcohol purchases be charged to federal research grants? | No, alcohol expenses cannot be charged to federal grants or sponsored projects under any circumstances. | `trinity_travel_policy.pdf` (P10) |
| **Q16** | False Premise | Does Chapel Hill permit first-class airfare for domestic staff travel? | No, first-class airfare is not permitted. Staff must travel by coach ticket and the Town does not pay for upgrades. | `chapel_hill_travel_policy.pdf` (P8) |

---

## Production Guarantees

1. **Zero Placeholders:** 100% executable code across all modules without `TODO`, `pass`, or mock stubs.
2. **Deterministic Responses:** Temperature set to `0.0` for groundedness and factuality.
3. **Citation Integrity:** Deduplicated source citations pairing document filename with exact 1-indexed page numbers. Irrelevant pages are never cited when answers are unavailable.
4. **Resilient Downloader & Seeder:** Automated scripts handle existing files, browser headers, retries, and fallback mirrors.
5. **Thread Safety & Persistence:** Document registry uses file locking and atomic writes, while ChromaDB persists data to disk.
