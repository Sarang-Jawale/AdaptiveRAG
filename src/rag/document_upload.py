"""
Document ingestion pipeline for Adaptive-RAG V2.

Flow:
  1. Read file bytes
  2. Load PDF/TXT content with metadata
  3. Enhance description with LLM
  4. Split into chunks
  5. Generate embeddings
  6. Upsert chunks into Qdrant (with user_id + doc_id metadata)
  7. Store document record in MongoDB
  8. Return doc_id and chunk_count

Multiple documents per session coexist — uploading document B does NOT
replace document A.  Qdrant points are tagged with doc_id so individual
documents can be deleted later.
"""

import asyncio
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException, UploadFile
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.models import PointStruct

from src.config.settings import settings
from src.core.logger import get_logger
from src.db.mongo_client import db
from src.db.qdrant_client import get_qdrant_client
from src.llms.openai import embeddings
from src.tools.common_tools import enhance_description_with_llm

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
BATCH_SIZE = 100  # Qdrant upsert batch size


async def process_and_upload_document(
    file: UploadFile,
    description: str,
    user_id: str,
) -> dict:
    """
    Full ingestion pipeline. Returns {"doc_id": str, "chunk_count": int}.

    Raises HTTPException on invalid file type or processing failure.
    """
    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Supported: PDF, TXT.",
        )

    # 1. Read bytes (fast; fine on event loop)
    file_bytes = await file.read()

    # 2. Write to temp file and load content
    docs = await _load_document(file_bytes, filename, suffix)

    # 3. Enhance description with LLM
    enhanced_description = await enhance_description_with_llm(description)
    logger.info("document_upload | enhanced description ready for %r", filename)

    # 4. Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    chunks = await asyncio.to_thread(splitter.split_documents, docs)
    logger.info("document_upload | %d chunks from %r", len(chunks), filename)

    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="Document produced no text chunks. It may be empty or image-only.",
        )

    # 5. Generate embeddings (batched)
    texts = [c.page_content for c in chunks]
    embeddings_list: list[list[float]] = await embeddings.aembed_documents(texts)

    # 6. Build Qdrant PointStructs
    doc_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    points: list[PointStruct] = []
    qdrant_ids: list[str] = []

    for i, (chunk, vector) in enumerate(zip(chunks, embeddings_list)):
        chunk_id = str(uuid.uuid4())
        qdrant_ids.append(chunk_id)
        points.append(
            PointStruct(
                id=chunk_id,
                vector=vector,
                payload={
                    "user_id": user_id,
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "filename": filename,
                    "description": enhanced_description,
                    "page": int(chunk.metadata.get("page", 0)),
                    "chunk_index": i,
                    "content": chunk.page_content,
                    "char_count": len(chunk.page_content),
                    "uploaded_at": now,
                },
            )
        )

    # 7. Upsert to Qdrant in batches
    qdrant = get_qdrant_client()
    for batch_start in range(0, len(points), BATCH_SIZE):
        batch = points[batch_start : batch_start + BATCH_SIZE]
        await asyncio.to_thread(
            qdrant.upsert,
            collection_name=settings.QDRANT_COLLECTION,
            points=batch,
            wait=True,
        )
    logger.info(
        "document_upload | upserted %d points for doc_id=%s user_id=%s",
        len(points), doc_id, user_id,
    )

    # 8. Persist document record in MongoDB
    doc_record = {
        "doc_id": doc_id,
        "user_id": user_id,
        "filename": filename,
        "description": enhanced_description,
        "chunk_count": len(chunks),
        "qdrant_ids": qdrant_ids,
        "uploaded_at": now,
    }
    await db["documents"].insert_one(doc_record)
    logger.info("document_upload | MongoDB record saved doc_id=%s", doc_id)

    return {"doc_id": doc_id, "chunk_count": len(chunks)}


async def delete_document(doc_id: str, user_id: str) -> bool:
    """
    Delete a document's Qdrant points and MongoDB record.

    The user_id check ensures a session can only delete its own documents.
    Returns True if deleted, False if the document was not found.
    """
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

    record = await db["documents"].find_one(
        {"doc_id": doc_id, "user_id": user_id}
    )
    if not record:
        return False

    qdrant = get_qdrant_client()
    await asyncio.to_thread(
        qdrant.delete,
        collection_name=settings.QDRANT_COLLECTION,
        points_selector=FilterSelector(
            filter=Filter(
                must=[
                    FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                    FieldCondition(key="user_id", match=MatchValue(value=user_id)),
                ]
            )
        ),
        wait=True,
    )
    await db["documents"].delete_one({"doc_id": doc_id, "user_id": user_id})
    logger.info("document_upload | deleted doc_id=%s user_id=%s", doc_id, user_id)
    return True


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

async def _load_document(file_bytes: bytes, filename: str, suffix: str) -> list:
    """Write bytes to a temp file, load with the appropriate loader, clean up."""

    def _sync_load() -> list:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(tmp_path)
            else:
                loader = TextLoader(tmp_path, encoding="utf-8")
            return loader.load()
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to load file '{filename}': {exc}",
            ) from exc
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return await asyncio.to_thread(_sync_load)
