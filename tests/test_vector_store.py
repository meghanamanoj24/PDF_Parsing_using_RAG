"""
Unit tests for app.core.vector_store

Tests cover:
- add_document / list_documents round-trip
- duplicate detection via SHA-256 hash
- add_chunks and search return correct structure
- delete_document removes document and its chunks
- search with document_filter restricts results
- search on empty store returns empty list
"""

import json
import shutil
import pytest
from pathlib import Path
from unittest.mock import patch

# We patch INDEX_FILE to a temp path so tests don't touch the real store.
import app.core.vector_store as vs


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    """Redirect the vector store index to a temp file for each test."""
    tmp_index = tmp_path / "index.json"
    monkeypatch.setattr(vs, "INDEX_FILE", tmp_index)
    # Also patch the imported symbol inside the module
    import app.config as cfg
    monkeypatch.setattr(cfg, "INDEX_FILE", tmp_index)
    yield tmp_index


# ── add_document / list_documents ─────────────────────────────


def test_add_and_list_document():
    vs.add_document("doc1.pdf", "hash_abc", {"num_pages": 5})
    docs = vs.list_documents()
    assert "doc1.pdf" in docs
    assert docs["doc1.pdf"]["num_pages"] == 5


def test_list_documents_empty():
    assert vs.list_documents() == {}


# ── duplicate detection ───────────────────────────────────────


def test_is_duplicate_returns_none_if_new():
    vs.add_document("doc1.pdf", "hash_001", {})
    assert vs.is_duplicate("hash_999") is None


def test_is_duplicate_returns_name_if_found():
    vs.add_document("doc1.pdf", "hash_abc", {})
    result = vs.is_duplicate("hash_abc")
    assert result == "doc1.pdf"


# ── add_chunks / search ───────────────────────────────────────


def _make_chunk(doc, page, content):
    return {"chunk_id": f"{doc}-{page}", "document_name": doc,
            "page_number": page, "content": content}


def test_add_and_search_chunks():
    vs.add_document("ai.pdf", "h1", {})
    vs.add_chunks([_make_chunk("ai.pdf", 1, "machine learning neural networks deep AI")])
    results = vs.search("machine learning", top_k=3)
    assert len(results) >= 1
    assert results[0]["document_name"] == "ai.pdf"


def test_search_empty_store():
    results = vs.search("anything", top_k=5)
    assert results == []


def test_search_returns_at_most_top_k():
    vs.add_document("d.pdf", "h2", {})
    for i in range(10):
        vs.add_chunks([_make_chunk("d.pdf", i + 1, f"content about topic {i}")])
    results = vs.search("content", top_k=3)
    assert len(results) <= 3


def test_search_result_has_score():
    vs.add_document("d.pdf", "h3", {})
    vs.add_chunks([_make_chunk("d.pdf", 1, "artificial intelligence")])
    results = vs.search("AI", top_k=1)
    assert "score" in results[0]
    assert isinstance(results[0]["score"], float)


# ── document_filter ───────────────────────────────────────────


def test_search_with_document_filter():
    vs.add_document("doc_a.pdf", "ha", {})
    vs.add_document("doc_b.pdf", "hb", {})
    vs.add_chunks([_make_chunk("doc_a.pdf", 1, "python programming language")])
    vs.add_chunks([_make_chunk("doc_b.pdf", 1, "python programming language")])

    results = vs.search("python", top_k=10, document_filter="doc_a.pdf")
    assert all(r["document_name"] == "doc_a.pdf" for r in results)


# ── delete_document ───────────────────────────────────────────


def test_delete_removes_document_and_chunks():
    vs.add_document("to_delete.pdf", "hd", {})
    vs.add_chunks([_make_chunk("to_delete.pdf", 1, "some content here")])

    vs.delete_document("to_delete.pdf")
    assert "to_delete.pdf" not in vs.list_documents()
    results = vs.search("some content", top_k=10)
    assert all(r["document_name"] != "to_delete.pdf" for r in results)


def test_delete_nonexistent_document_no_error():
    # Should not raise
    vs.delete_document("ghost.pdf")
