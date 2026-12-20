# Insightz: Multi-Tenant RAG Document Intelligence Platform

[![FastAPI Badge](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Google Gemini Badge](https://img.shields.io/badge/Google%20Gemini-8E75C2?style=for-the-badge&logo=googlegemini&logoColor=white)](https://deepmind.google/technologies/gemini)
[![FAISS Badge](https://img.shields.io/badge/FAISS-FF6F00?style=for-the-badge&logo=cpu&logoColor=white)](https://github.com/facebookresearch/faiss)
[![LangChain Badge](https://img.shields.io/badge/LangChain-1C3C3A?style=for-the-badge&logo=chainlink&logoColor=white)](https://langchain.com)
[![SQLite Badge](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlalchemy.org)
[![HTML5 & JS Badge](https://img.shields.io/badge/HTML5%20%26%20JS-E34F26?style=for-the-badge&logo=html5&logoColor=white)](#)

### 🚀 [Live Demo → insightz-ztez.onrender.com](https://insightz-ztez.onrender.com)

> Hosted on Render's free tier: the first visit after a quiet period can take about a minute to wake up, and demo accounts and uploads reset whenever the server restarts.

### ▶️ Demo Video (1:39, no audio)

A full walkthrough: upload, AI summaries, cited answers, the "not in the documents" guardrail and cross-document analysis.

https://github.com/user-attachments/assets/8aa4f2f4-9224-4dad-8f77-17e186dd68eb

Insightz is a multi-tenant Retrieval-Augmented Generation (RAG) application. Users upload PDFs and images into a private library; Insightz extracts the text page by page, classifies and summarizes each document, and indexes it for semantic search. Questions are answered **only from the user's own documents**, with a citation to the exact file and page, and the system says so plainly when the answer isn't in the documents.

![App Screenshot](docs/hero.png)

---

## 👥 Project Background

Insightz started as a **team project** in December 2025. That first version had
the core idea working: uploading documents, Gemini-based question answering and a
simple web interface.

After the team project ended, I continued developing it on my own. My work since
then (June 2026 onwards, visible in the commit history):

* **Security hardening:** bcrypt password hashing, required strong JWT secrets,
  username validation to block path traversal, password length limits, sanitized
  error responses, and removal of leaked credentials and personal data from git.
* **Multi-tenant isolation:** per-user FAISS indexes, owner filtering on every
  search, and replacement of stale chunks when a file is re-uploaded.
* **Data layer:** migrated user and document storage from flat JSON files to
  SQLite with SQLAlchemy.
* **RAG improvements:** page-by-page PDF extraction for page-level citations, an
  in-memory index cache, a grounded prompt that refuses to answer from outside
  the documents, and fixes to embedding-dimension and CORS issues.
* **Engineering quality:** structured JSON logging, configurable models and
  chunking, a pytest API test suite, and pinned dependencies.
* **Deployment & docs:** deployed the app on Render with automatic deploys from
  GitHub, recorded a demo video, and rewrote this README.

---

## ✨ What It Does

| Feature | Details |
|---------|---------|
| **Private document libraries** | Each user signs up and gets an isolated library and vector index. |
| **PDF & image ingestion** | PDFs are parsed page by page with `pdfplumber`; images (`.png`, `.jpg`, `.jpeg`, `.webp`) are transcribed with Gemini Vision. |
| **Auto-classification & summaries** | Every upload is classified (Resume / Invoice / General, or Picture for images) and gets a one-paragraph AI summary. |
| **Grounded Q&A with citations** | Answers cite the source file and page, e.g. `Source: Q3-Report.pdf (Page 2)`. |
| **Anti-hallucination guardrail** | If the documents don't contain the answer, the reply is `"I cannot find the answer in the provided documents."` |
| **Cross-document analysis** | Select several documents and generate one report that connects their findings. |

---

## 🏗️ System Architecture

The system coordinates ingestion and retrieval through a multi-tenant isolation layer, with an in-memory index cache to avoid repeated disk loads.

```mermaid
graph TD
    subgraph "Ingestion Flow (Write)"
        A[User Upload: PDF/Image] --> B[FastAPI Endpoint /upload]
        B --> C{Validation & Guard}
        C -->|Type Allowlist & Max Size| D[Secure Temp File: uuid4]
        D --> E{File Parser}
        E -->|PDF: pdfplumber| F[Page-wise Extraction]
        E -->|Image: Gemini Vision| G[OCR & Transcription]
        F & G --> H[Zero-Shot LLM Classifier + Summary]
        H -->|Resume / Invoice / General / Picture| I[Recursive Character Text Splitter]
        I -->|Configurable Chunks| J[Gemini Embeddings]
        J --> K[Per-User FAISS Index: Disk]
        K --> L[Save Metadata: SQLite via SQLAlchemy]
    end

    subgraph "Retrieval Flow (Read)"
        M[User Query] --> N[FastAPI Endpoint /search]
        N --> O{In-Memory FAISS Cache}
        O -->|Hit| P[Get Vector Store Object]
        O -->|Miss| Q[Load User's Index from Disk]
        Q --> P
        P --> R[Similarity Search: Top-4 Chunks]
        R --> S[Defense-in-depth: Owner Filter]
        S --> T[Grounded Prompt Template]
        T --> U[Gemini Chat Model: configurable]
        U --> V[Citation: Filename + Page]
        V --> W[User Response]
    end
```

---

## ⚡ Key Engineering Highlights

* **Multi-Tenant Isolation:** Each user has a separate FAISS index on disk (`faiss_index_<username>`). Every chunk is tagged with its owner, retrieval filters by owner, and results are filtered by owner a second time before an answer is built (defense in depth against cross-tenant leakage).
* **In-Memory Index Caching:** A user's FAISS index is loaded from disk once and kept in memory for later queries. The cached index is invalidated automatically when that user uploads a new document.
* **Anti-Hallucination Guardrails:** The QA prompt restricts the model to the retrieved context and gives it an exact phrase to return when the context can't answer the question.
* **Audit-Ready Citations:** Each answer carries the filename and page number of its source chunk.
* **Safe Re-Uploads:** Re-uploading a file replaces its old chunks instead of duplicating them, and if merging into an existing index fails, the existing index is left untouched.
* **Security Hardening:** bcrypt-hashed passwords; 24-hour JWT sessions; the server refuses to start without a strong `JWT_SECRET_KEY` (32+ characters); usernames are validated against a strict pattern; passwords are 8–72 bytes (bcrypt's limit); uploads are checked against a file-type allowlist and a size limit; unhandled errors return a generic message instead of internal details.
* **Structured Logging:** JSON logs include operation names, usernames and latency for ingestion and search.
* **Configurable Models & Hyperparameters:** Chat model, embedding model, embedding dimensions and chunking are all environment variables, so a retired model or a tuning change needs no code change.

---

## 🧰 Tech Stack

| Layer | Technology |
|-------|------------|
| API server | FastAPI, Uvicorn |
| RAG pipeline | LangChain (`RetrievalQA`), FAISS |
| AI models | Google Gemini: chat model for answers/classification/summaries, `gemini-embedding-001` for embeddings |
| Parsing | pdfplumber (PDFs), Gemini Vision (images) |
| Storage | SQLite + SQLAlchemy (users, document metadata), FAISS index files (vectors) |
| Auth | JWT (`python-jose`), bcrypt |
| Frontend | Vanilla HTML/CSS/JS, served by FastAPI |
| Hosting | Render (web service) |

---

## 📁 Project Structure

```
Insightz/
├── backend/
│   ├── main.py            # FastAPI app: auth, upload, search, cross-summary, static frontend
│   ├── ingest.py          # Parsing, classification, summaries, chunking, embeddings, FAISS
│   ├── database.py        # SQLAlchemy models (User, DocumentMetadata) on SQLite
│   ├── logger_setup.py    # Structured JSON logging
│   ├── requirements.txt
│   ├── .env.example
│   ├── scripts/           # Developer utilities
│   └── tests/             # pytest API tests
├── frontend/
│   ├── login.html         # Sign-in / sign-up
│   └── index.html         # Console: library, upload, search, cross-document analysis
└── docs/                  # Screenshots
```

---

## 🚀 Getting Started

### Prerequisites
* Python 3.10–3.13 (Python 3.14 is not yet supported by the LangChain version used)
* A Google Gemini API key (free at [aistudio.google.com](https://aistudio.google.com))

### Installation

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/vaibhavi466/Insightz.git
   cd Insightz
   ```

2. **Set Up the Virtual Environment:**
   ```bash
   cd backend
   python -m venv venv

   # Windows
   .\venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables:**
   Copy `backend/.env.example` to `backend/.env` and fill in the two required values:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   JWT_SECRET_KEY=at_least_32_random_characters
   ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
   MAX_UPLOAD_SIZE_MB=20
   EMBEDDING_MODEL=models/gemini-embedding-001
   GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
   EMBEDDING_DIMENSIONS=768
   RAG_CHUNK_SIZE=1500
   RAG_CHUNK_OVERLAP=150
   ```
   To generate a strong JWT secret:
   ```bash
   python -c "import secrets; print(secrets.token_urlsafe(48))"
   ```

5. **Start the API Server:**
   ```bash
   uvicorn main:app --reload
   ```

6. **Open the Console:**
   Go to **http://127.0.0.1:8000**. FastAPI serves the frontend from the same address, so no separate frontend server is needed.

### Running Tests

The API tests cover the health check, sign-up validation, the sign-up and login flow, and protection of authenticated routes. They use a separate throwaway SQLite database and make no Gemini calls. From `backend/`, with your `.env` in place:

```bash
python -m pytest -q tests
```

---

## ⚙️ Environment Variables

| Variable | Default Value | Description |
|----------|---------------|-------------|
| `GOOGLE_API_KEY` | *(Required)* | Gemini API key used for chat, vision and embeddings. |
| `JWT_SECRET_KEY` | *(Required)* | Signs JWT session tokens. Must be at least 32 characters, or the server won't start. |
| `GEMINI_CHAT_MODEL` | `gemini-3.5-flash-lite` | Gemini model for answers, classification, summaries and image transcription. |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | Gemini model for document embeddings. |
| `EMBEDDING_DIMENSIONS` | `768` | Output vector size for embeddings. |
| `RAG_CHUNK_SIZE` | `1500` | Size of text chunks, in characters. |
| `RAG_CHUNK_OVERLAP` | `150` | Overlap between neighbouring chunks, in characters. |
| `MAX_UPLOAD_SIZE_MB` | `20` | Largest file the upload endpoint accepts. |
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated CORS origins. Only needed if the frontend is served from a different address. |

---

## 🔗 API Overview

| Method | Endpoint | Auth | Request Body / Parameters | Description |
|--------|----------|------|---------------------------|-------------|
| `POST` | `/signup` | None | `{username, password}` | Registers a user (username: 3–32 letters, digits, `_` or `-`; password: 8–72 bytes). |
| `POST` | `/login` | None | `{username, password}` | Returns a signed JWT valid for 24 hours. |
| `POST` | `/upload` | JWT | `file` (multipart form) | Validates, parses, classifies, summarizes, embeds and indexes a file. |
| `POST` | `/search` | JWT | `{query}` (JSON body) | Returns a grounded answer and its citation. |
| `GET` | `/documents` | JWT | None | Lists the user's documents with category and summary. |
| `POST` | `/cross-summary` | JWT | `{filenames}` | Generates a report connecting the selected documents. |
| `GET` | `/health` | None | None | Health check for the hosting platform. |

---

## ☁️ Deployment (Render)

The live demo runs as a single Render web service; FastAPI serves both the API and the frontend.

| Setting | Value |
|---------|-------|
| Root directory | `backend` |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| Health check path | `/health` |
| Environment | `GOOGLE_API_KEY`, `JWT_SECRET_KEY`, `PYTHON_VERSION=3.13`, plus any variables above |

Pushes to `main` redeploy automatically. On the free plan the disk is temporary, so accounts and uploaded documents reset on every restart or redeploy; attaching a persistent disk (paid plan) keeps them.

---

## 🗺️ Future Roadmap

* **Managed Vector Store:** Move from per-user FAISS files to a managed vector database (e.g., Qdrant, Milvus or pgvector) for persistence and scale.
* **Asynchronous Ingestion Queue:** Run parsing and embedding in background workers (e.g., Celery or RQ) so large uploads don't block requests.
* **Frontend Framework Migration:** Port the Vanilla JS frontend to React or Next.js, with HttpOnly-cookie sessions.
* **RAG Evaluation Harness:** Measure retrieval faithfulness, context recall and answer relevance with RAGAS or TruLens.
* **Hybrid Retrieval:** Combine BM25 keyword search with FAISS semantic search using reciprocal rank fusion (RRF).
* **OCR for Scanned PDFs:** Add OCR (e.g., Tesseract or Gemini Vision) for image-only PDF pages.

---

## 📸 UI Previews

### 1. Authentication Portal
![Login Interface](docs/login_preview.png)

### 2. Semantic Search Console
![Search Console](docs/search_preview.png)

### 3. Document Library & Upload
![Upload Interface](docs/upload_preview.png)
