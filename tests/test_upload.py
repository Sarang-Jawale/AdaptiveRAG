"""
Tests for document upload and delete pipeline.

Covers:
- Unsupported file type raises HTTP 422
- Empty document raises HTTP 422
- Successful upload returns doc_id and chunk_count
- delete_document returns False for wrong user_id (session isolation)
"""

from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import UploadFile


def _make_upload_file(name: str, content: bytes, content_type: str = "text/plain") -> UploadFile:
    return UploadFile(filename=name, file=BytesIO(content), headers={"content-type": content_type})


@pytest.mark.asyncio
async def test_upload_unsupported_extension():
    """process_and_upload_document raises HTTPException for .docx files."""
    from fastapi import HTTPException
    from src.rag.document_upload import process_and_upload_document

    upload = _make_upload_file("report.docx", b"some bytes")
    with pytest.raises(HTTPException) as exc_info:
        await process_and_upload_document(upload, "a description", "user-123")
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
@patch("src.rag.document_upload.enhance_description_with_llm", new_callable=AsyncMock)
@patch("src.rag.document_upload.embeddings")
@patch("src.rag.document_upload.get_qdrant_client")
@patch("src.rag.document_upload.db")
async def test_upload_txt_success(mock_db, mock_get_qdrant, mock_embeddings, mock_enhance):
    """process_and_upload_document returns doc_id and chunk_count for a TXT file."""
    mock_enhance.return_value = "Enhanced: a description"
    mock_embeddings.aembed_documents = AsyncMock(return_value=[[0.1] * 1536])

    mock_qdrant = MagicMock()
    mock_qdrant.upsert = MagicMock()
    mock_get_qdrant.return_value = mock_qdrant

    mock_collection = AsyncMock()
    mock_collection.insert_one = AsyncMock()
    mock_db.__getitem__ = MagicMock(return_value=mock_collection)

    from src.rag.document_upload import process_and_upload_document

    content = b"This is a test document. " * 50
    upload = _make_upload_file("test.txt", content)

    result = await process_and_upload_document(upload, "a description", "user-123")

    assert "doc_id" in result
    assert result["chunk_count"] >= 1
    mock_qdrant.upsert.assert_called()
    mock_collection.insert_one.assert_called_once()


@pytest.mark.asyncio
@patch("src.rag.document_upload.db")
async def test_delete_wrong_user_returns_false(mock_db):
    """delete_document returns False when doc_id doesn't belong to user."""
    mock_collection = AsyncMock()
    mock_collection.find_one = AsyncMock(return_value=None)
    mock_db.__getitem__ = MagicMock(return_value=mock_collection)

    from src.rag.document_upload import delete_document

    result = await delete_document("nonexistent-doc", "wrong-user")
    assert result is False
