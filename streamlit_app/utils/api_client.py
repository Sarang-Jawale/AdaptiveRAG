"""
HTTP client for the Adaptive-RAG V2 FastAPI backend.

All Rust-auth functions (create_user, login_user, get_api_token) have been
removed.  Session isolation is achieved via the X-Session-ID header, which
maps directly to the user's session_id stored in Streamlit session state.
"""

import logging
import os

import requests

logger = logging.getLogger(__name__)

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("API_KEY", "")  # Empty string = no auth in dev


def _headers(session_id: str | None = None) -> dict:
    """Build common request headers."""
    h = {}
    if API_KEY:
        h["X-API-Key"] = API_KEY
    if session_id:
        h["X-Session-ID"] = session_id
    return h


def query_backend(query: str, session_id: str) -> dict:
    """
    POST /rag/query.

    Returns the full result dict so the caller can access route, sources,
    latency, etc.  Returns {"content": "<error text>"} on failure.
    """
    try:
        response = requests.post(
            f"{BACKEND_URL}/rag/query",
            json={"query": query, "session_id": session_id},
            headers=_headers(session_id),
            timeout=120,
        )
        if response.status_code == 200:
            return response.json().get("result", {})
        logger.error("query_backend error %s: %s", response.status_code, response.text)
        return {"content": f"Backend error {response.status_code}: {response.text}"}
    except requests.RequestException as exc:
        logger.exception("query_backend request failed: %s", exc)
        return {"content": f"Connection error: {exc}"}


def document_upload_rag(file, description: str, session_id: str) -> dict:
    """
    POST /rag/documents/upload.

    Returns {"success": True, "doc_id": ..., "chunk_count": ...} or
    {"success": False, "error": ...}.
    """
    headers = _headers(session_id)
    headers["X-Description"] = description
    try:
        response = requests.post(
            f"{BACKEND_URL}/rag/documents/upload",
            files={"file": (file.name, file.getvalue(), file.type)},
            headers=headers,
            timeout=180,
        )
        if response.status_code == 200:
            data = response.json()
            return {"success": True, "doc_id": data.get("doc_id"), "chunk_count": data.get("chunk_count")}
        logger.error("upload error %s: %s", response.status_code, response.text)
        return {"success": False, "error": f"HTTP {response.status_code}: {response.text}"}
    except requests.RequestException as exc:
        logger.exception("document_upload request failed: %s", exc)
        return {"success": False, "error": str(exc)}


def list_documents(session_id: str) -> list[dict]:
    """GET /rag/documents. Returns list of document records."""
    try:
        response = requests.get(
            f"{BACKEND_URL}/rag/documents",
            headers=_headers(session_id),
            timeout=30,
        )
        if response.status_code == 200:
            return response.json().get("documents", [])
        logger.error("list_documents error %s: %s", response.status_code, response.text)
        return []
    except requests.RequestException as exc:
        logger.exception("list_documents request failed: %s", exc)
        return []


def delete_document(doc_id: str, session_id: str) -> bool:
    """DELETE /rag/documents/{doc_id}. Returns True on success."""
    try:
        response = requests.delete(
            f"{BACKEND_URL}/rag/documents/{doc_id}",
            headers=_headers(session_id),
            timeout=30,
        )
        return response.status_code == 200
    except requests.RequestException as exc:
        logger.exception("delete_document request failed: %s", exc)
        return False
