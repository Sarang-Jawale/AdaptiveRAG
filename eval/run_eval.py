"""
Adaptive-RAG V2 — Evaluation Runner

Usage:
    # Run against a live API:
    python eval/run_eval.py --api-url http://127.0.0.1:8000 --session-id eval-001

    # Skip document-required items (run routing + general tests only):
    python eval/run_eval.py --api-url http://127.0.0.1:8000 --skip-doc-required

    # Run only specific categories:
    python eval/run_eval.py --api-url http://127.0.0.1:8000 --categories general search

    # Save results to a file:
    python eval/run_eval.py --api-url http://127.0.0.1:8000 --output eval/results/run_001.json

IMPORTANT:
    This runner executes real queries against the live API.
    Results depend on the actual LLM, retrieval system, and available documents.
    Do NOT fabricate or modify result numbers.

V1 vs V2 comparison:
    V1 cannot be executed directly — it has architectural incompatibilities
    (Rust auth service required, FAISS vectorstore, no session isolation).
    To compare: run V2 eval, record results, then describe V1 behavior from
    the V1 audit (qualitative comparison only — no fabricated V1 numbers).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

# Add project root to path so we can import eval.metrics
sys.path.insert(0, str(Path(__file__).parent.parent))
from eval.metrics import compute_summary, format_report

DATASET_PATH = Path(__file__).parent / "dataset" / "benchmark.json"
RESULTS_DIR = Path(__file__).parent / "results"


def load_dataset() -> dict:
    with open(DATASET_PATH, encoding="utf-8") as f:
        return json.load(f)


def run_query(api_url: str, query: str, session_id: str, api_key: str = "") -> dict:
    """POST /rag/query and return the parsed result dict."""
    headers = {}
    if api_key:
        headers["X-API-Key"] = api_key
    try:
        t0 = time.perf_counter()
        response = requests.post(
            f"{api_url}/rag/query",
            json={"query": query, "session_id": session_id},
            headers=headers,
            timeout=120,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        if response.status_code == 200:
            result = response.json().get("result", {})
            result["_http_latency_ms"] = latency_ms
            return result
        else:
            return {
                "error": f"HTTP {response.status_code}: {response.text}",
                "_http_latency_ms": latency_ms,
            }
    except requests.RequestException as exc:
        return {"error": str(exc), "_http_latency_ms": 0.0}


def evaluate(
    api_url: str,
    session_id: str,
    api_key: str = "",
    skip_doc_required: bool = True,
    categories: list[str] | None = None,
) -> tuple[list[dict], dict]:
    """
    Run all eligible benchmark items and return (raw_results, summary).

    raw_results: list of dicts with query, expected_route, actual_route, answer, etc.
    summary: aggregate metrics from metrics.py
    """
    dataset = load_dataset()
    items = dataset["items"]

    if categories:
        items = [i for i in items if i.get("category") in categories]
    if skip_doc_required:
        items = [i for i in items if not i.get("document_required", False)]

    print(f"\nRunning {len(items)} benchmark items (session_id={session_id})")
    print(f"API: {api_url}")
    print("-" * 60)

    raw_results = []
    for item in items:
        query = item["query"]
        print(f"[{item['id']}] {query[:70]}...")

        api_result = run_query(api_url, query, session_id, api_key)

        if "error" in api_result:
            print(f"  ERROR: {api_result['error']}")
            record = {
                "id": item["id"],
                "category": item["category"],
                "query": query,
                "expected_route": item.get("expected_route"),
                "actual_route": None,
                "answer": "",
                "error": api_result["error"],
                "latency_ms": api_result.get("_http_latency_ms", 0.0),
                "retry_count": 0,
                "relevant_count": 0,
                "retrieved_count": 0,
                "web_escalated": False,
                "is_faithful": None,
                "regenerated": False,
                "node_trace": [],
            }
        else:
            actual_route = api_result.get("route", "")
            answer = api_result.get("content", "")
            match = actual_route == item.get("expected_route")
            status = "✓" if match else "✗"
            if item.get("expected_route"):
                print(f"  route: {actual_route} (expected: {item.get('expected_route')}) {status}")
            else:
                print(f"  route: {actual_route}")
            print(f"  latency: {api_result.get('latency_ms', 0):.0f}ms | "
                  f"retries: {api_result.get('retry_count', 0)} | "
                  f"faithful: {api_result.get('is_faithful')}")

            record = {
                "id": item["id"],
                "category": item["category"],
                "query": query,
                "expected_route": item.get("expected_route"),
                "actual_route": actual_route,
                "answer": answer,
                "sources": api_result.get("sources", []),
                "latency_ms": api_result.get("latency_ms", api_result.get("_http_latency_ms", 0.0)),
                "retry_count": api_result.get("retry_count", 0),
                "relevant_count": api_result.get("relevant_count", 0),
                "retrieved_count": api_result.get("retrieved_count", 0),
                "web_escalated": api_result.get("web_escalated", False),
                "is_faithful": api_result.get("is_faithful"),
                "regenerated": api_result.get("regenerated", False),
                "node_trace": api_result.get("node_trace", []),
            }

        raw_results.append(record)

    summary = compute_summary(raw_results, dataset["items"])
    return raw_results, summary


def save_results(raw_results: list[dict], summary: dict, output_path: Path) -> None:
    """Save raw results + summary to a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "results": raw_results,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Adaptive-RAG V2 evaluation runner")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="FastAPI base URL")
    parser.add_argument("--session-id", default="eval-session-001", help="Session ID for the eval run")
    parser.add_argument("--api-key", default="", help="X-API-Key header value (leave empty if not configured)")
    parser.add_argument("--skip-doc-required", action="store_true", default=True,
                        help="Skip items that require document uploads (default: True)")
    parser.add_argument("--no-skip-doc-required", dest="skip_doc_required", action="store_false",
                        help="Include document-required items (documents must be pre-uploaded)")
    parser.add_argument("--categories", nargs="*", help="Only run items in these categories")
    parser.add_argument("--output", help="Save results to this JSON file path")
    args = parser.parse_args()

    # Health check
    try:
        health = requests.get(f"{args.api_url}/health", timeout=5)
        if health.status_code != 200:
            print(f"ERROR: API health check failed ({health.status_code}). Is the server running?")
            sys.exit(1)
        print(f"API health: OK (version={health.json().get('version', '?')})")
    except requests.RequestException as exc:
        print(f"ERROR: Cannot reach API at {args.api_url}: {exc}")
        sys.exit(1)

    raw_results, summary = evaluate(
        api_url=args.api_url,
        session_id=args.session_id,
        api_key=args.api_key,
        skip_doc_required=args.skip_doc_required,
        categories=args.categories,
    )

    print("\n")
    print(format_report(summary))

    if args.output:
        save_results(raw_results, summary, Path(args.output))
    else:
        # Auto-save with timestamp
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        default_path = RESULTS_DIR / f"eval_{ts}.json"
        save_results(raw_results, summary, default_path)


if __name__ == "__main__":
    main()
