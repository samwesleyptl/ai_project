# 🧠 Adaptive RAG System

**Django + LangChain + LangGraph + Qdrant + Docker**

An Adaptive Retrieval-Augmented Generation system that intelligently routes queries, retrieves and grades documents, generates grounded answers, and self-corrects when hallucinations are detected.

## Architecture

```
User Query → Router → [retrieve | direct_answer]
                ↓
           Retrieve (Qdrant)
                ↓
         Grade Documents (LLM)
                ↓
       [generate | rewrite_query → re-retrieve]
                ↓
         Hallucination Check
                ↓
       [return answer | regenerate]
```

### LangGraph Pipeline Nodes
| Node | Purpose |
|------|---------|
| **Router** | Classifies if query needs retrieval or direct answer |
| **Retrieve** | Searches Qdrant vector store for relevant chunks |
| **Grade Documents** | LLM evaluates each document's relevance |
| **Generate** | Produces answer grounded in retrieved context |
| **Rewrite Query** | Reformulates question for better retrieval |
| **Hallucination Check** | Validates answer is supported by sources |

## Tech Stack
- **Django + DRF** — Web framework & REST API
- **LangChain** — Document loading, splitting, embeddings, LLM chains
- **LangGraph** — Stateful graph orchestration with conditional routing
- **Qdrant** — Vector database (Docker container)
- **OpenAI** — Embeddings (text-embedding-3-small) + LLM (gpt-4o-mini)
- **Docker Compose** — Container orchestration

## Quick Start

### 1. Clone & Configure
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 2. Run with Docker
```bash
docker-compose up --build
```

### 3. Open the UI
Navigate to **http://localhost:8000**

### 4. Upload Documents
Use the sidebar to upload `.txt`, `.md`, or `.csv` files.

### 5. Ask Questions
Type your question in the chat — the pipeline will retrieve, grade, and generate an answer with source citations.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web chat interface |
| POST | `/api/query` | Ask a question `{"question": "..."}` |
| POST | `/api/ingest` | Upload a document (multipart form) |
| GET | `/api/health` | Health check + Qdrant status |
| GET | `/api/collections` | List Qdrant collections |

## Project Structure
```
├── docker-compose.yml        # Qdrant + App containers
├── Dockerfile                # App image
├── requirements.txt          # Python deps
├── .env.example              # Env template
├── manage.py                 # Django CLI
├── config/                   # Django settings
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── rag/                      # Main app
│   ├── views.py              # API views
│   ├── urls.py               # URL routing
│   ├── serializers.py        # DRF serializers
│   ├── ingestion.py          # Doc loading pipeline
│   ├── graph/                # LangGraph pipeline
│   │   ├── state.py          # Graph state schema
│   │   ├── nodes.py          # Processing nodes
│   │   ├── edges.py          # Routing logic
│   │   └── builder.py        # Graph assembly
│   └── templates/rag/
│       └── index.html        # Chat UI
└── data/                     # Document storage
    └── sample.txt            # Sample knowledge base
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | **Required.** OpenAI API key |
| `LLM_MODEL` | `gpt-4o-mini` | LLM model for generation |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `QDRANT_HOST` | `qdrant` | Qdrant hostname |
| `QDRANT_PORT` | `6333` | Qdrant REST port |
| `QDRANT_COLLECTION` | `rag_documents` | Collection name |
"# ai_project" 
