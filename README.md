# Adaptive-RAG V2

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.11x-green.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.5.x-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Tests](https://img.shields.io/badge/Tests-48%20passing-brightgreen.svg)](tests/)

A production-quality **Adaptive Retrieval-Augmented Generation** system built with LangGraph.

The system routes every query to the most appropriate knowledge source — uploaded documents, live web search, or direct LLM response — using a structured classification step. When document retrieval is insufficient, the system rewrites the query and retries; if retries fail, it escalates to web search. Every answer is verified for faithfulness and regenerated if necessary.

---

## Architecture

```
User query
    │
    ▼
[classify_query]  ──── structured LLM → "index" | "general" | "search"
    │
    ├── "general" ──► [general_llm] ──► END
    │
    ├── "search"  ──► [web_search] ──► [generate] ──► [verify_answer]
    │                                                       ├── faithful → END
    │                                                       └── unfaithful → [regenerate] → END
    │
    └── "index"   ──► [retrieve_chunks] ──► [grade_context]
                                                 │
                                                 ├── sufficient ──► [generate] ──► [verify_answer] ──► ...
                                                 │
                                                 ├── retry (retry_count < MAX_RETRIES)
                                                 │         └──► [rewrite_query] ──► [retrieve_chunks] ↑
                                                 │
                                                 └── escalate (retry_count ≥ MAX_RETRIES)
                                                           └──► [web_search] ──► [generate] ──► ...
```

---

## Adaptive Workflow

| Step | Node | Description |
|------|------|-------------|
| 1 | `classify_query` | Routes to `index`, `general`, or `search` using structured LLM output |
| 2a | `retrieve_chunks` | Embeds query → searches Qdrant with `user_id` filter |
| 2b | `grade_context` | Evaluates whether retrieved chunks sufficiently answer the question |
| 3 | `rewrite_query` | Rewrites query for better retrieval; increments `retry_count` |
| 4 | `web_search` | Tavily API search (direct route or escalation after MAX_RETRIES) |
| 5 | `generate` | GPT-4o generates answer from evidence + original question |
| 6 | `verify_answer` | Checks whether generated answer is grounded in retrieved evidence |
| 7 | `regenerate` | Produces a stricter, citation-only answer if verification fails |

**Loop invariants:**
- `original_query` is never modified
- `current_query` is updated only by `rewrite_query`
- `retry_count` is bounded by `MAX_RETRIES` (default: 2)
- One regeneration maximum per query (checked by `route_after_verify`)
- `node_trace` records every node visited in order

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Workflow | LangGraph `StateGraph` with conditional edges and bounded loops |
| LLM | OpenAI GPT-4o (structured output for routing, grading, verification) |
| Embeddings | OpenAI `text-embedding-ada-002` |
| Vector store | Qdrant (persistent, cloud-ready; per-session `user_id` filtering) |
| Chat history | MongoDB / Motor (async; bounded by `MAX_HISTORY_MESSAGES`) |
| Document ingestion | LangChain `PyPDFLoader` / `TextLoader` + `RecursiveCharacterTextSplitter` |
| Web search | Tavily API |
| API | FastAPI (async, `X-API-Key` auth, `X-Session-ID` isolation) |
| UI | Streamlit |
| Configuration | `pydantic-settings` `BaseSettings` (single source of truth) |
| Logging | Python `logging` with structured format |
| Testing | pytest + pytest-asyncio (48 tests, all unit/mock) |
| Deployment | Docker + docker-compose |

---

## Repository Structure

```
Adaptive-Rag/
├── src/
│   ├── api/
│   │   └── routes.py           # POST /rag/query, /rag/documents/*
│   ├── config/
│   │   ├── settings.py         # Unified Settings(BaseSettings)
│   │   └── prompts.yaml        # All prompt templates
│   ├── core/
│   │   └── logger.py           # Structured logging setup
│   ├── db/
│   │   ├── mongo_client.py     # Motor async MongoDB client
│   │   └── qdrant_client.py    # QdrantClient singleton + init
│   ├── llms/
│   │   └── openai.py           # llm + embeddings singletons
│   ├── memory/
│   │   └── chat_history_mongo.py  # Bounded MongoDB chat history
│   ├── models/
│   │   ├── state.py            # LangGraph State TypedDict
│   │   ├── grade.py            # GradeResult (sufficient: bool)
│   │   ├── route_identifier.py # RouteIdentifier (route: Literal)
│   │   └── verification_result.py  # VerificationResult (faithful + unsupported_claims)
│   ├── rag/
│   │   ├── nodes.py            # All graph node implementations
│   │   ├── graph_builder.py    # Graph wiring + compilation
│   │   └── document_upload.py  # Async ingestion pipeline
│   ├── tools/
│   │   ├── graph_tools.py      # route_after_classify/grade/verify
│   │   └── common_tools.py     # LLM-enhanced description
│   └── main.py                 # FastAPI app + lifespan
├── streamlit_app/
│   ├── home.py                 # Session entry (no auth)
│   ├── pages/chat.py           # Chat + document management
│   └── utils/api_client.py     # HTTP client for FastAPI
├── eval/
│   ├── dataset/benchmark.json  # 16-item benchmark dataset
│   ├── metrics.py              # Metric computations (no LLM)
│   ├── run_eval.py             # Evaluation runner
│   └── README.md               # Evaluation documentation
├── tests/                      # 48 unit tests (all mock external services)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Setup

### Prerequisites

- Python 3.11+
- [Qdrant Cloud account](https://cloud.qdrant.io/) or self-hosted Qdrant
- MongoDB Atlas or local MongoDB
- OpenAI API key
- Tavily API key (for web search)

### Install

```bash
git clone <repo-url>
cd Adaptive-Rag
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API keys
```

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | Yes | — | OpenAI API key |
| `TAVILY_API_KEY` | Yes | — | Tavily web search key |
| `MONGODB_URL` | Yes | `mongodb://localhost:27017` | MongoDB connection string |
| `MONGODB_DB_NAME` | No | `adaptive_rag` | Database name |
| `QDRANT_URL` | Yes | `http://localhost:6333` | Qdrant endpoint URL |
| `QDRANT_API_KEY` | No | — | Qdrant API key (cloud) |
| `QDRANT_COLLECTION` | No | `adaptive_rag_docs` | Collection name |
| `API_KEY` | No | — | Shared API key for `X-API-Key` header |
| `RETRIEVAL_TOP_K` | No | `6` | Max chunks to retrieve per query |
| `RETRIEVAL_SCORE_THRESHOLD` | No | `0.60` | Minimum similarity score |
| `MAX_RETRIES` | No | `2` | Max query rewrites before web escalation |
| `MAX_HISTORY_MESSAGES` | No | `20` | Max messages loaded from chat history |
| `CHUNK_SIZE` | No | `1000` | Characters per document chunk |
| `CHUNK_OVERLAP` | No | `150` | Overlap between adjacent chunks |
| `LOG_LEVEL` | No | `INFO` | Python logging level |

---

## Running Locally

```bash
# Start the FastAPI backend
uvicorn src.main:app --reload

# In a separate terminal — start the Streamlit UI
streamlit run streamlit_app/home.py
```

API: http://127.0.0.1:8000

UI: http://localhost:8501

API docs: http://127.0.0.1:8000/docs

---

## Running with Docker

```bash
cp .env.example .env  # fill in API keys
docker-compose up
```

Services start on:
- FastAPI: http://localhost:8000
- Streamlit: http://localhost:8501

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness check |
| `POST` | `/rag/query` | Run the adaptive RAG pipeline |
| `POST` | `/rag/documents/upload` | Ingest a PDF or TXT document |
| `GET` | `/rag/documents` | List documents for the current session |
| `DELETE` | `/rag/documents/{doc_id}` | Delete a document (ownership verified) |

### POST /rag/query

**Request:**
```json
{ "query": "What does the document say about authentication?", "session_id": "my-session-id" }
```

**Response:**
```json
{
  "result": {
    "content": "The document describes OAuth 2.0 flow [auth_guide.pdf, p.4].",
    "route": "index",
    "sources": [{"doc_id": "...", "filename": "auth_guide.pdf", "page": 4}],
    "node_trace": ["classify_query", "retrieve_chunks", "grade_context", "generate", "verify_answer"],
    "retry_count": 0,
    "regenerated": false,
    "is_faithful": true,
    "retrieved_count": 5,
    "relevant_count": 3,
    "web_escalated": false,
    "latency_ms": 2341.5,
    "token_usage": {}
  }
}
```

### Authentication

When `API_KEY` is set, all endpoints require the `X-API-Key` header.
When `API_KEY` is empty, endpoints are open (development mode).

### Session isolation

Every request includes a `session_id`. Documents uploaded with a session ID are only retrievable by queries from the same session. Qdrant filters by `user_id == session_id` on every search.

---

## Document Management

- Upload PDF or TXT files via `POST /rag/documents/upload` or the Streamlit sidebar
- Documents are chunked → embedded → stored in Qdrant (with `user_id`, `doc_id`, page metadata)
- MongoDB stores metadata: filename, description, chunk count, upload time
- Multiple documents per session are supported and queried simultaneously
- Delete operations verify session ownership before removing from Qdrant and MongoDB
- Re-uploading the same file creates a new document record with a new `doc_id`

---

## Evaluation

```bash
# Basic eval (no documents required)
python eval/run_eval.py --api-url http://127.0.0.1:8000

# Full eval with documents pre-uploaded
python eval/run_eval.py --api-url http://127.0.0.1:8000 \
  --session-id YOUR_SESSION_ID \
  --no-skip-doc-required \
  --output eval/results/run_001.json
```

See [eval/README.md](eval/README.md) for full documentation.

---

## V1 vs V2

| Dimension | V1 | V2 |
|-----------|----|----|
| Vector store | FAISS (in-memory, ephemeral) | Qdrant (persistent, filterable) |
| Session isolation | None (shared index) | Per-session `user_id` filter |
| Multi-document | No (one description.txt) | Yes (multiple docs per session) |
| Adaptive routing | Linear pipeline | Rewrite loop + web escalation |
| Hallucination check | Not implemented (code stub) | `verify_answer` + `regenerate` |
| Configuration | Two conflicting systems | Single `Settings(BaseSettings)` |
| Auth | Rust service required | Session ID via API header |
| Event loop | Blocking sync calls | Fully async (asyncio.to_thread for I/O) |
| Chat history | Unbounded | Bounded (`MAX_HISTORY_MESSAGES`) |
| Context building | `state["messages"][-1]` | Named state fields |
| Tests | None | 48 unit tests |

> V1 cannot be executed directly — it requires a Rust authentication service that is not part of this repository. Benchmark numbers for V1 cannot be provided without running V1 on its original infrastructure.

---

## Running Tests

```bash
# All tests (mocks external services)
python -m pytest tests/ -v

# Specific test file
python -m pytest tests/test_adaptive.py -v

# Evaluation framework tests
python -m pytest tests/test_eval.py -v
```

**Test counts (48 total):**
- `test_routing.py` — 7 tests (classify_query node + route_after_classify)
- `test_retrieval.py` — 4 tests (retrieve_chunks, grade_context)
- `test_adaptive.py` — 12 tests (route_after_grade, rewrite_query, retry bounds)
- `test_verification.py` — 6 tests (verify_answer, regenerate)
- `test_upload.py` — 3 tests (upload, delete, ownership)
- `test_health.py` — 3 tests (health endpoint, API key auth)
- `test_eval.py` — 13 tests (metric functions, dataset loading)

---

## Known Limitations

1. **LLM non-determinism**: Routing and grading decisions may vary across runs for borderline queries.
2. **No LLM judge**: Faithfulness is self-reported by `verify_answer` using the same model that generated the answer. An independent judge model would be more rigorous.
3. **Synchronous Qdrant client**: The Qdrant Python client is sync; wrapped in `asyncio.to_thread`. A native async client would be cleaner.
4. **No streaming**: Answers are returned complete; streaming would improve perceived latency.
5. **Single-user auth**: Session ID approach is not multi-tenant auth. Add real auth for production.

---

## Future Work

- **Stage C**: Structured logging to file/OTLP, token usage tracking per node, latency histogram
- **Hybrid retrieval**: BM25 + dense vector fusion (reciprocal rank fusion)
- **Cross-encoder reranking**: Rerank retrieved chunks before grading
- **Answer streaming**: SSE streaming from generate node
- **Evaluation with golden answers**: Semantic similarity vs. human-written reference answers
- **Multi-turn retrieval**: Use conversation history to refine retrieval queries
