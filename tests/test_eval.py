"""
Tests for the evaluation framework (metrics.py).

All metric functions are pure computations — no LLM, no network.
"""

import json
from pathlib import Path

import pytest

from eval.metrics import (
    avg_latency_ms,
    citation_rate,
    compute_summary,
    faithfulness_rate,
    keyword_coverage,
    regeneration_rate,
    retry_rate,
    routing_accuracy,
    web_escalation_rate,
)


# ---------------------------------------------------------------------------
# Fixture: sample results
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_results():
    return [
        {
            "id": "gen_001",
            "category": "general",
            "expected_route": "general",
            "actual_route": "general",
            "answer": "The attention mechanism uses query, key, and value matrices.",
            "latency_ms": 1200.0,
            "retry_count": 0,
            "retrieved_count": 0,
            "relevant_count": 0,
            "web_escalated": False,
            "is_faithful": True,
            "regenerated": False,
        },
        {
            "id": "search_001",
            "category": "search",
            "expected_route": "search",
            "actual_route": "search",
            "answer": "NVIDIA stock is at $450 today [Web: https://finance.example.com/nvda].",
            "latency_ms": 3500.0,
            "retry_count": 0,
            "retrieved_count": 0,
            "relevant_count": 0,
            "web_escalated": False,
            "is_faithful": True,
            "regenerated": False,
        },
        {
            "id": "index_001",
            "category": "index",
            "expected_route": "index",
            "actual_route": "index",
            "answer": "The document discusses AI architectures [report.pdf, p.3].",
            "latency_ms": 2200.0,
            "retry_count": 0,
            "retrieved_count": 5,
            "relevant_count": 3,
            "web_escalated": False,
            "is_faithful": True,
            "regenerated": False,
        },
        {
            "id": "insufficient_001",
            "category": "insufficient",
            "expected_route": "index",
            "actual_route": "index",
            "answer": "I could not find sufficient information.",
            "latency_ms": 4100.0,
            "retry_count": 2,
            "retrieved_count": 2,
            "relevant_count": 0,
            "web_escalated": True,
            "is_faithful": True,
            "regenerated": False,
        },
        {
            "id": "regen_001",
            "category": "index",
            "expected_route": "index",
            "actual_route": "general",  # wrong route
            "answer": "Some answer without citations.",
            "latency_ms": 1800.0,
            "retry_count": 0,
            "retrieved_count": 3,
            "relevant_count": 2,
            "web_escalated": False,
            "is_faithful": False,
            "regenerated": True,
        },
    ]


@pytest.fixture
def benchmark_items():
    return [
        {
            "id": "gen_001",
            "expected_answer_contains": ["attention", "query", "key", "value"],
        },
        {
            "id": "search_001",
            "expected_answer_contains": [],  # no keyword check for live data
        },
        {
            "id": "index_001",
            "expected_answer_contains": ["AI", "architecture"],
        },
        {
            "id": "insufficient_001",
            "expected_answer_contains": ["insufficient", "not find"],
        },
        {
            "id": "regen_001",
            "expected_answer_contains": ["answer"],
        },
    ]


# ---------------------------------------------------------------------------
# Routing accuracy
# ---------------------------------------------------------------------------

def test_routing_accuracy_all_correct(sample_results):
    # All 5 items have expected_route; regen_001 has actual_route=general (wrong)
    acc = routing_accuracy(sample_results)
    assert 0.0 < acc <= 1.0
    # 4 out of 5 correct (gen, search, index, insufficient all match; regen_001 doesn't)
    assert acc == pytest.approx(4 / 5)


def test_routing_accuracy_no_expected_route():
    results = [{"actual_route": "general"}]  # no expected_route
    assert routing_accuracy(results) == 0.0


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def test_citation_rate_with_doc_citations(sample_results):
    rate = citation_rate(sample_results)
    # index_001 has [report.pdf, p.3], search_001 has [Web: ...]
    assert rate > 0.0


def test_citation_rate_empty():
    results = [{"answer": "No citations here at all."}]
    assert citation_rate(results) == 0.0


# ---------------------------------------------------------------------------
# Adaptive behavior
# ---------------------------------------------------------------------------

def test_web_escalation_rate(sample_results):
    rate = web_escalation_rate(sample_results)
    # Items with actual_route=index: index_001, insufficient_001 (regen_001 has actual=general)
    # insufficient_001 is web_escalated; index_001 is not → 1/2 = 0.5
    assert rate == pytest.approx(1 / 2)


def test_retry_rate(sample_results):
    rate = retry_rate(sample_results)
    # Items with actual_route=index: index_001 (retry=0), insufficient_001 (retry=2) → 1/2 = 0.5
    assert rate == pytest.approx(1 / 2)


def test_regeneration_rate(sample_results):
    rate = regeneration_rate(sample_results)
    # 1 out of 5 has regenerated=True
    assert rate == pytest.approx(1 / 5)


def test_faithfulness_rate(sample_results):
    rate = faithfulness_rate(sample_results)
    # 5 items with is_faithful set; 4 are True, 1 is False
    assert rate == pytest.approx(4 / 5)


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------

def test_avg_latency_ms(sample_results):
    avg = avg_latency_ms(sample_results)
    expected = (1200 + 3500 + 2200 + 4100 + 1800) / 5
    assert avg == pytest.approx(expected)


def test_p95_latency_ms(sample_results):
    from eval.metrics import p95_latency_ms
    p95 = p95_latency_ms(sample_results)
    # Sorted: [1200, 1800, 2200, 3500, 4100]; idx=3 at 95th percentile → 3500
    assert p95 == 3500.0


# ---------------------------------------------------------------------------
# Keyword coverage
# ---------------------------------------------------------------------------

def test_keyword_coverage(sample_results, benchmark_items):
    coverage = keyword_coverage(sample_results, benchmark_items)
    # gen_001: answer contains "attention", "query", "key", "value" → hit
    # index_001: answer contains "AI" → hit (case-insensitive check)
    # insufficient_001: answer contains "insufficient" → hit
    # regen_001: answer contains "answer" → hit
    # search_001: no keywords expected → excluded
    assert coverage > 0.0


# ---------------------------------------------------------------------------
# Benchmark dataset can be loaded
# ---------------------------------------------------------------------------

def test_benchmark_dataset_loads():
    dataset_path = Path(__file__).parent.parent / "eval" / "dataset" / "benchmark.json"
    assert dataset_path.exists(), "benchmark.json missing"
    with open(dataset_path) as f:
        data = json.load(f)
    assert "items" in data
    assert len(data["items"]) > 0
    # All items have required fields
    for item in data["items"]:
        assert "id" in item
        assert "query" in item
        assert "category" in item


# ---------------------------------------------------------------------------
# compute_summary returns all expected keys
# ---------------------------------------------------------------------------

def test_compute_summary_structure(sample_results, benchmark_items):
    summary = compute_summary(sample_results, benchmark_items)
    assert "routing" in summary
    assert "retrieval" in summary
    assert "adaptive" in summary
    assert "generation" in summary
    assert "latency" in summary
    assert summary["n_queries"] == 5
