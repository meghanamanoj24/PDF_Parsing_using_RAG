# Local Document Intelligence RAG System

A fully **local** Retrieval-Augmented Generation (RAG) system built with FastAPI. Upload PDF documents, index them, and query them with AI-powered extractive answers — no external API key required, no data leaves your machine.

---

## Features

| Feature | Description |
|---|---|
| **PDF Ingestion** | Upload single or multiple PDFs via drag-and-drop UI |
| **Text Processing** | Whitespace collapse, line-wrap joining, header/footer deduplication |
| **Chunking** | Sliding-window word chunker with configurable overlap |
| **Local Embeddings** | Hashing vectorizer (no sentence-transformers) + cosine similarity |
| **Vector Store** | JSON-file store with SHA-256 duplicate detection |
| **RAG Chat** | Extractive summarization with sentence scoring |
| **Confidence Scores** | Low-confidence filtering when similarity < threshold |
| **Chat History** | Session-based in-memory conversation tracking |
| **SSE Streaming** | Word-by-word streaming responses via Server-Sent Events |
| **Multi-doc Filtering** | Restrict queries to a specific document |
| **Health Check** | `GET /health` for status and indexed doc count |
| **Premium UI** | Dark glassmorphism design, chat bubbles, source accordion |

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the server

```bash
uvicorn app.main:app --reload
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

---

## API Reference

### Document Management

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/documents/upload` | Upload one or more PDFs (multipart) |
| `GET` | `/api/documents/` | List all indexed documents |
| `DELETE` | `/api/documents/{name}` | Remove a document and its chunks |

### Chat

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/chat/` | Send a query, receive extractive answer + sources |
| `GET` | `/api/chat/stream` | Server-Sent Events streaming response |
| `GET` | `/api/chat/history` | Retrieve session conversation history |
| `DELETE` | `/api/chat/history` | Clear session conversation history |

### System

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check: status + indexed document count |
| `GET` | `/docs` | Interactive OpenAPI docs (Swagger UI) |

---

## Chat Request Format

```json
POST /api/chat/
{
  "query": "What are the main conclusions?",
  "session_id": "my-session",
  "document_filter": "my_report.pdf",
  "confidence_threshold": 0.05
}
```

**Response:**
```json
{
  "answer": "- Key finding... (Source: my_report.pdf, Page 3)\n...",
  "sources": [
    {
      "document_name": "my_report.pdf",
      "page_number": 3,
      "chunk_id": "a1b2c3d4",
      "snippet": "The study found that...",
      "score": 0.8732
    }
  ],
  "confidence": 0.8732,
  "low_confidence": false,
  "session_id": "my-session"
}
```

---

## Configuration (`app/config.py`)

| Setting | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 300 | Words per chunk |
| `CHUNK_OVERLAP` | 50 | Word overlap between chunks |
| `EMBEDDING_DIM` | 512 | Hashing vectorizer dimension |
| `TOP_K` | 5 | Chunks retrieved per query |
| `ANSWER_SENTENCES` | 5 | Max sentences in extractive answer |

---

## Running Tests

```bash
pytest tests/ -v
```

Tests use `tmp_path` fixtures and monkeypatching so they never touch the real vector store.

---

## Architecture

```
app/
├── main.py              # FastAPI app, routes, health check
├── config.py            # Centralized configuration
├── api/
│   ├── routes_upload.py # PDF upload, list, delete
│   └── routes_chat.py   # Chat, streaming, history endpoints
├── core/
│   ├── pdf_parser.py    # pypdf extraction + error handling
│   ├── text_cleaner.py  # Whitespace, header/footer cleanup
│   ├── chunker.py       # Sliding-window chunker
│   ├── embeddings.py    # Hashing vectorizer + cosine similarity
│   ├── vector_store.py  # JSON index, CRUD, search
│   ├── rag_chat.py      # RAG orchestration + confidence scoring
│   └── chat_history.py  # In-memory session history manager
├── models/
│   └── schemas.py       # Pydantic request/response models
├── templates/
│   ├── index.html       # Upload page (drag-and-drop)
│   └── chat.html        # Chat page (SSE streaming, bubbles)
└── static/
    └── style.css        # Premium dark UI styles
tests/
├── test_chunker.py
├── test_embeddings.py
├── test_pdf_parser.py
├── test_vector_store.py
└── test_rag_chat.py
```
