# Adaptive-RAG V2 — Evaluation Framework

## Overview

This evaluation framework measures the actual behavior of the Adaptive-RAG V2 system.
All metrics are computed from real system outputs — no numbers are fabricated or estimated.

## Structure

```
eval/
├── dataset/
│   └── benchmark.json    # 16 benchmark items across 6 categories
├── results/              # Created at runtime; stores JSON evaluation outputs
├── metrics.py            # All metric computation (no LLM calls)
├── run_eval.py           # Evaluation runner (hits live API)
└── README.md             # This file
```

## Benchmark Dataset

`dataset/benchmark.json` contains 16 representative items:

| Category | Count | Purpose |
|----------|-------|---------|
| `general` | 3 | Test that general knowledge routes correctly to LLM |
| `search` | 3 | Test that live-data queries route to web search |
| `index` | 3 | Test document retrieval (requires document uploads) |
| `insufficient` | 2 | Test adaptive rewrite + escalation behavior |
| `routing_accuracy` | 3 | Explicit routing verification |
| `citation_verification` | 1 | Verify citation format in answers |
| `multi_doc` | 1 | Multi-document retrieval |

Items with `document_required: true` need documents uploaded to the session before running.

## Running the Evaluation

### Prerequisites

1. Start the FastAPI backend:
   ```bash
   uvicorn src.main:app --reload
   ```

2. (Optional) Configure your `.env` with valid API keys.

### Basic Run (no documents needed)

```bash
python eval/run_eval.py --api-url http://127.0.0.1:8000
```

This skips document-required items and evaluates general knowledge + search routing.

### Full Run (with documents)

1. Upload documents using the Streamlit UI or API
2. Note the session ID
3. Run:
   ```bash
   python eval/run_eval.py \
     --api-url http://127.0.0.1:8000 \
     --session-id YOUR_SESSION_ID \
     --no-skip-doc-required
   ```

### Specific Categories

```bash
python eval/run_eval.py --categories general search
```

### Save Results

```bash
python eval/run_eval.py --output eval/results/my_run.json
```

## Metrics

| Metric | Description | Requires |
|--------|-------------|---------|
| `routing.accuracy` | % of queries routed correctly | expected_route in benchmark |
| `retrieval.hit_rate` | % of index queries with ≥1 relevant chunk | Qdrant + document |
| `retrieval.avg_retrieved_chunks` | Mean chunks per index query | Qdrant + document |
| `adaptive.retry_rate` | % of index queries that triggered a rewrite | Qdrant + document |
| `adaptive.web_escalation_rate` | % of index queries that escalated to web | Qdrant + Tavily |
| `adaptive.regeneration_rate` | % of answers that were regenerated | OpenAI |
| `adaptive.faithfulness_rate` | % of answers the system's verifier marked faithful | OpenAI |
| `generation.citation_rate` | % of answers with ≥1 citation | OpenAI |
| `generation.keyword_coverage` | % of items with expected keywords found | OpenAI |
| `latency.avg_ms` | Mean end-to-end latency | Live run |
| `latency.p95_ms` | 95th percentile latency | Live run |

## V1 vs V2 Comparison

### Why V1 Cannot Be Executed Directly

V1 requires:
- A Rust authentication service (`http://localhost:8080`)
- FAISS vectorstore (no persistence, resets on restart)
- JWT-based session management (not available without the Rust service)

These components are not available in this repository. A fair comparison requires
running V1 on its original infrastructure.

### Qualitative Comparison (From V1 Audit)

| Dimension | V1 | V2 |
|-----------|----|----|
| Retrieval | FAISS (ephemeral, in-process) | Qdrant (persistent, cloud-ready) |
| Session isolation | None (shared FAISS index) | Per-session `user_id` filter in Qdrant |
| Multi-document | No (one description.txt) | Yes (MongoDB metadata + Qdrant by doc_id) |
| Adaptive routing | Fixed pipeline (no rewrite) | Rewrite loop → web escalation |
| Hallucination check | Absent (verify_answer was a stub) | Structured `VerificationResult` + regeneration |
| Configuration | Two conflicting config systems | Single `Settings(BaseSettings)` |
| Chat history | Unbounded | Bounded by `MAX_HISTORY_MESSAGES` |
| Context building | `state["messages"][-1]` (stale) | Named state fields (`context_str`, `generated_answer`) |

### Fabrication Policy

**No V1 performance numbers are claimed in this repository.**
The above table is qualitative, derived from the V1 code audit.
If you want quantitative V1 metrics, you must run V1 on its original infrastructure
and record actual outputs using a comparable dataset.

## Limitations

1. **LLM non-determinism**: Repeated runs on the same benchmark may produce different results.
2. **Self-reported faithfulness**: The `faithfulness_rate` metric uses the system's own verifier,
   not an independent judge. For rigorous evaluation, use a separate judge model.
3. **Document-dependent items**: Items with `document_required: true` depend on which
   documents are uploaded and their actual content.
4. **Tavily availability**: `search` route tests require a valid `TAVILY_API_KEY`.
5. **No golden answers**: The benchmark does not include human-written reference answers.
   Answer correctness is measured only via keyword matching, not semantic similarity.

## Extending the Dataset

To add new benchmark items, append to `dataset/benchmark.json` following the existing schema.
Items without `expected_route` are excluded from routing accuracy calculations.
Items without `expected_answer_contains` are excluded from keyword coverage calculations.
