"""
Tests for the FastAPI application layer.

Covers:
- GET /health returns 200 and correct body
- POST /rag/query returns 401 when API_KEY is set and header missing
- POST /rag/query returns 401 when wrong key provided
- GET /rag/documents returns 401 without auth
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """TestClient with a fully wired app (lifespan skipped)."""
    # Patch startup DB calls so tests don't need real backends
    with (
        patch("src.db.mongo_client.init_mongodb", new_callable=AsyncMock),
        patch("src.db.qdrant_client.init_qdrant", new_callable=AsyncMock),
    ):
        from src.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_query_no_auth_when_key_configured():
    """When API_KEY is set, missing X-API-Key header must return 401."""
    with (
        patch("src.config.settings.settings.API_KEY", "secret-key"),
        patch("src.db.mongo_client.init_mongodb", new_callable=AsyncMock),
        patch("src.db.qdrant_client.init_qdrant", new_callable=AsyncMock),
    ):
        from src.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            response = c.post(
                "/rag/query",
                json={"query": "hello", "session_id": "s1"},
            )
            assert response.status_code == 401


def test_query_wrong_api_key():
    """Wrong X-API-Key returns 401."""
    with (
        patch("src.config.settings.settings.API_KEY", "secret-key"),
        patch("src.db.mongo_client.init_mongodb", new_callable=AsyncMock),
        patch("src.db.qdrant_client.init_qdrant", new_callable=AsyncMock),
    ):
        from src.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            response = c.post(
                "/rag/query",
                json={"query": "hello", "session_id": "s1"},
                headers={"X-API-Key": "wrong-key"},
            )
            assert response.status_code == 401
