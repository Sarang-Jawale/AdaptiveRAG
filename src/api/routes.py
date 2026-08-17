"""
FastAPI route handlers for Adaptive-RAG V2.

Endpoints:
  POST /rag/query                  — run the RAG pipeline and return an answer
  POST /rag/documents/upload       — ingest a document into Qdrant
  GET  /rag/documents              — list documents for the current session
  DELETE /rag/documents/{doc_id}   — delete a specific document

Authentication:
  All endpoints require the X-API-Key header when API_KEY is configured.
  The session_id in each request acts as the user/document isolation key.
"""

import time
from typing import Optional

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from fastapi.security.api_key import APIKeyHeader
from langchain_core.messages import AIMessage, HumanMessage

from src.config.settings import settings
from src.core.logger import get_logger
from src.memory.chat_history_mongo import ChatHistory
from src.models.query_request import QueryRequest
from src.models.state import State
from src.rag.document_upload import delete_document, process_and_upload_document
from src.rag.graph_builder import builder

logger = get_logger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# API Key authentication
# ---------------------------------------------------------------------------

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: Optional[str] = Depends(_api_key_header)) -> None:
    """Enforce X-API-Key when API_KEY is set in configuration."""
    if not settings.API_KEY:
        return  # No key configured — open in development
    if api_key != settings.API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


# ---------------------------------------------------------------------------
# POST /rag/query
# ---------------------------------------------------------------------------

@router.post("/rag/query")
async def rag_query(
    req: QueryRequest,
    _: None = Depends(verify_api_key),
) -> dict:
    """
    Run the adaptive RAG pipeline for a user query.

    The session_id field doubles as the user/document isolation key — all
    documents uploaded with the same session_id are available for retrieval.
    """
    start = time.perf_counter()

    # Load chat history from MongoDB (bounded to MAX_HISTORY_MESSAGES)
    chat_history = ChatHistory.get_session_history(req.session_id)
    await chat_history.add_message(HumanMessage(content=req.query))
    messages = await chat_history.get_messages()

    # Build the initial graph state
    initial_state: State = {
        "messages": messages,
        "user_id": req.session_id,
        "original_query": req.query,
        "current_query": req.query,
        "route": "",
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "context_str": "",
        "web_sources": [],
        "retry_count": 0,
        "MAX_RETRIES": settings.MAX_RETRIES,
        "generated_answer": "",
        "is_faithful": None,
        "regenerated": False,
        "node_trace": [],
        "token_usage": {},
    }

    # Invoke the graph asynchronously (does not block the event loop)
    result: State = await builder.ainvoke(initial_state)

    answer: str = result.get("generated_answer") or ""
    if not answer:
        # Fallback: extract from last message if generated_answer not set
        msgs = result.get("messages", [])
        answer = msgs[-1].content if msgs else ""

    # Persist the assistant's answer to MongoDB
    await chat_history.add_message(AIMessage(content=answer))

    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    # Build sources list from relevant chunks + web sources
    doc_sources = _extract_sources(result.get("relevant_chunks", []))
    web_srcs = [
        {"title": s.get("title", ""), "url": s.get("url", ""), "type": "web"}
        for s in result.get("web_sources", [])
    ]
    sources = doc_sources + web_srcs

    node_trace = result.get("node_trace", [])
    token_usage = result.get("token_usage", {})

    logger.info(
        "rag_query | session=%s | route=%s | latency=%.0fms | faithful=%s | nodes=%s",
        req.session_id,
        result.get("route", "?"),
        latency_ms,
        result.get("is_faithful"),
        node_trace,
    )

    return {
        "result": {
            "content": answer,
            "route": result.get("route", ""),
            "sources": sources,
            "node_trace": node_trace,
            "retry_count": result.get("retry_count", 0),
            "regenerated": result.get("regenerated", False),
            "is_faithful": result.get("is_faithful"),
            "retrieved_count": len(result.get("retrieved_chunks", [])),
            "relevant_count": len(result.get("relevant_chunks", [])),
            "web_escalated": bool(result.get("web_sources")),
            "token_usage": token_usage,
            "latency_ms": latency_ms,
        }
    }


# ---------------------------------------------------------------------------
# POST /rag/documents/upload
# ---------------------------------------------------------------------------

@router.post("/rag/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    description: str = Header(..., alias="X-Description"),
    session_id: str = Header(..., alias="X-Session-ID"),
    _: None = Depends(verify_api_key),
) -> dict:
    """
    Ingest a PDF or TXT document into the Qdrant vector store.

    Documents are tagged with session_id so they are only retrievable
    by queries from the same session.
    """
    result = await process_and_upload_document(
        file=file,
        description=description,
        user_id=session_id,
    )
    logger.info(
        "upload_document | session=%s | file=%s | doc_id=%s | chunks=%d",
        session_id, file.filename, result["doc_id"], result["chunk_count"],
    )
    return {"status": True, "doc_id": result["doc_id"], "chunk_count": result["chunk_count"]}


# ---------------------------------------------------------------------------
# GET /rag/documents
# ---------------------------------------------------------------------------

@router.get("/rag/documents")
async def list_documents(
    session_id: str = Header(..., alias="X-Session-ID"),
    _: None = Depends(verify_api_key),
) -> dict:
    """List all documents uploaded by the current session."""
    from src.db.mongo_client import db

    cursor = db["documents"].find(
        {"user_id": session_id},
        {"_id": 0, "qdrant_ids": 0},  # exclude internal fields
    )
    docs = await cursor.to_list(length=500)
    return {"documents": docs}


# ---------------------------------------------------------------------------
# DELETE /rag/documents/{doc_id}
# ---------------------------------------------------------------------------

@router.delete("/rag/documents/{doc_id}")
async def remove_document(
    doc_id: str,
    session_id: str = Header(..., alias="X-Session-ID"),
    _: None = Depends(verify_api_key),
) -> dict:
    """
    Delete a document from Qdrant and MongoDB.

    Sessions can only delete their own documents (user_id check is enforced
    inside delete_document).
    """
    deleted = await delete_document(doc_id=doc_id, user_id=session_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found for this session.",
        )
    return {"status": True, "doc_id": doc_id}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_sources(relevant_chunks: list) -> list[dict]:
    """Convert relevant_chunks to a deduplicated source list for the response."""
    seen: set[tuple] = set()
    sources: list[dict] = []
    for chunk in relevant_chunks:
        key = (chunk.get("doc_id", ""), chunk.get("filename", ""), chunk.get("page", 0))
        if key not in seen:
            seen.add(key)
            sources.append(
                {
                    "doc_id": chunk.get("doc_id", ""),
                    "filename": chunk.get("filename", ""),
                    "page": chunk.get("page", 0),
                    "chunk_id": chunk.get("chunk_id", ""),
                }
            )
    return sources
