"""
Evaluation metrics for Adaptive-RAG V2.

All metric functions accept raw evaluation results and return scalar scores.
No LLM calls are made here — this module is purely computational.

For LLM-based evaluation (answer correctness, faithfulness), see run_eval.py.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Routing accuracy
# ---------------------------------------------------------------------------

def routing_accuracy(results: list[dict]) -> float:
    """
    Fraction of test items where the system's actual route matches expected_route.

    Only counts items that have an expected_route field.
    Returns 0.0 if no items have expected_route.
    """
    eligible = [r for r in results if r.get("expected_route")]
    if not eligible:
        return 0.0
    correct = sum(
        1 for r in eligible
        if r.get("actual_route") == r.get("expected_route")
    )
    return correct / len(eligible)


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def retrieval_hit_rate(results: list[dict]) -> float:
    """
    Fraction of index-route queries where at least one relevant chunk was retrieved.

    A "hit" means relevant_count > 0.
    """
    index_results = [r for r in results if r.get("actual_route") == "index"]
    if not index_results:
        return 0.0
    hits = sum(1 for r in index_results if r.get("relevant_count", 0) > 0)
    return hits / len(index_results)


def avg_retrieved_chunks(results: list[dict]) -> float:
    """Average number of chunks retrieved per index query."""
    index_results = [r for r in results if r.get("actual_route") == "index"]
    if not index_results:
        return 0.0
    return sum(r.get("retrieved_count", 0) for r in index_results) / len(index_results)


def avg_relevant_chunks(results: list[dict]) -> float:
    """Average number of relevant (graded sufficient) chunks per index query."""
    index_results = [r for r in results if r.get("actual_route") == "index"]
    if not index_results:
        return 0.0
    return sum(r.get("relevant_count", 0) for r in index_results) / len(index_results)


# ---------------------------------------------------------------------------
# Citation verification
# ---------------------------------------------------------------------------

CITATION_PATTERN_DOC = re.compile(r"\[.+?,\s*p\.\d+\]")
CITATION_PATTERN_WEB = re.compile(r"\[Web:\s*https?://[^\]]+\]")


def citation_rate(results: list[dict]) -> float:
    """
    Fraction of answers that contain at least one properly formatted citation.

    Doc citations: [filename, p.N]
    Web citations: [Web: https://...]
    """
    if not results:
        return 0.0
    cited = sum(
        1 for r in results
        if CITATION_PATTERN_DOC.search(r.get("answer", ""))
        or CITATION_PATTERN_WEB.search(r.get("answer", ""))
    )
    return cited / len(results)


# ---------------------------------------------------------------------------
# Adaptive behavior metrics
# ---------------------------------------------------------------------------

def web_escalation_rate(results: list[dict]) -> float:
    """Fraction of index queries that escalated to web search."""
    index_results = [r for r in results if r.get("actual_route") == "index"]
    if not index_results:
        return 0.0
    escalated = sum(1 for r in index_results if r.get("web_escalated", False))
    return escalated / len(index_results)


def retry_rate(results: list[dict]) -> float:
    """Fraction of index queries that required at least one rewrite."""
    index_results = [r for r in results if r.get("actual_route") == "index"]
    if not index_results:
        return 0.0
    retried = sum(1 for r in index_results if r.get("retry_count", 0) > 0)
    return retried / len(index_results)


def avg_retry_count(results: list[dict]) -> float:
    """Average retry_count across index queries."""
    index_results = [r for r in results if r.get("actual_route") == "index"]
    if not index_results:
        return 0.0
    return sum(r.get("retry_count", 0) for r in index_results) / len(index_results)


def regeneration_rate(results: list[dict]) -> float:
    """Fraction of answers that were regenerated after verification failure."""
    if not results:
        return 0.0
    regen = sum(1 for r in results if r.get("regenerated", False))
    return regen / len(results)


def faithfulness_rate(results: list[dict]) -> float:
    """
    Fraction of answers where the system's own verifier marked is_faithful=True.

    Note: this is self-reported faithfulness, not human-verified.
    """
    verified = [r for r in results if r.get("is_faithful") is not None]
    if not verified:
        return 0.0
    faithful = sum(1 for r in verified if r.get("is_faithful", False))
    return faithful / len(verified)


# ---------------------------------------------------------------------------
# Latency and cost metrics
# ---------------------------------------------------------------------------

def avg_latency_ms(results: list[dict]) -> float:
    """Average end-to-end latency in milliseconds."""
    latencies = [r["latency_ms"] for r in results if "latency_ms" in r]
    return sum(latencies) / len(latencies) if latencies else 0.0


def p95_latency_ms(results: list[dict]) -> float:
    """95th percentile latency in milliseconds."""
    latencies = sorted(r["latency_ms"] for r in results if "latency_ms" in r)
    if not latencies:
        return 0.0
    idx = max(0, int(len(latencies) * 0.95) - 1)
    return latencies[idx]


# ---------------------------------------------------------------------------
# Answer content checks (keyword-based, no LLM required)
# ---------------------------------------------------------------------------

def keyword_coverage(results: list[dict], benchmark_items: list[dict]) -> float:
    """
    For items with expected_answer_contains, check if the answer includes
    at least one expected keyword (case-insensitive).

    Returns fraction of eligible items where at least one keyword was found.
    Items with empty expected_answer_contains are excluded.
    """
    item_map = {item["id"]: item for item in benchmark_items}
    eligible = 0
    covered = 0

    for r in results:
        item = item_map.get(r.get("id", ""))
        if not item:
            continue
        keywords = item.get("expected_answer_contains", [])
        if not keywords:
            continue
        eligible += 1
        answer_lower = r.get("answer", "").lower()
        if any(kw.lower() in answer_lower for kw in keywords):
            covered += 1

    return covered / eligible if eligible else 0.0


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

def compute_summary(results: list[dict], benchmark_items: list[dict]) -> dict:
    """
    Compute all metrics and return a structured summary dict.

    This is the canonical function to call from run_eval.py.
    """
    return {
        "n_queries": len(results),
        "routing": {
            "accuracy": routing_accuracy(results),
        },
        "retrieval": {
            "hit_rate": retrieval_hit_rate(results),
            "avg_retrieved_chunks": avg_retrieved_chunks(results),
            "avg_relevant_chunks": avg_relevant_chunks(results),
        },
        "adaptive": {
            "retry_rate": retry_rate(results),
            "avg_retry_count": avg_retry_count(results),
            "web_escalation_rate": web_escalation_rate(results),
            "regeneration_rate": regeneration_rate(results),
            "faithfulness_rate": faithfulness_rate(results),
        },
        "generation": {
            "citation_rate": citation_rate(results),
            "keyword_coverage": keyword_coverage(results, benchmark_items),
        },
        "latency": {
            "avg_ms": avg_latency_ms(results),
            "p95_ms": p95_latency_ms(results),
        },
    }


def format_report(summary: dict) -> str:
    """Format summary dict as a human-readable text report."""
    lines = [
        "=" * 60,
        "Adaptive-RAG V2 — Evaluation Report",
        "=" * 60,
        f"Queries evaluated: {summary['n_queries']}",
        "",
        "Routing",
        f"  Accuracy:              {summary['routing']['accuracy']:.1%}",
        "",
        "Retrieval (index route only)",
        f"  Hit rate:              {summary['retrieval']['hit_rate']:.1%}",
        f"  Avg retrieved chunks:  {summary['retrieval']['avg_retrieved_chunks']:.1f}",
        f"  Avg relevant chunks:   {summary['retrieval']['avg_relevant_chunks']:.1f}",
        "",
        "Adaptive behavior",
        f"  Retry rate:            {summary['adaptive']['retry_rate']:.1%}",
        f"  Avg retry count:       {summary['adaptive']['avg_retry_count']:.2f}",
        f"  Web escalation rate:   {summary['adaptive']['web_escalation_rate']:.1%}",
        f"  Regeneration rate:     {summary['adaptive']['regeneration_rate']:.1%}",
        f"  Faithfulness (self):   {summary['adaptive']['faithfulness_rate']:.1%}",
        "",
        "Generation quality",
        f"  Citation rate:         {summary['generation']['citation_rate']:.1%}",
        f"  Keyword coverage:      {summary['generation']['keyword_coverage']:.1%}",
        "",
        "Latency",
        f"  Average (ms):          {summary['latency']['avg_ms']:.0f}",
        f"  P95 (ms):              {summary['latency']['p95_ms']:.0f}",
        "=" * 60,
        "",
        "IMPORTANT: These metrics reflect actual system behavior on the",
        "benchmark dataset. No numbers are fabricated or estimated.",
        "Faithfulness is self-reported by the system's own verifier.",
        "For human-validated quality metrics, run LLM-as-judge evaluation.",
    ]
    return "\n".join(lines)
