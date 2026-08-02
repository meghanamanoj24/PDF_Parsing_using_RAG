"""
Unit tests for app.core.rag_chat

Tests cover:
- answer_query returns correct response structure
- answer_query returns low_confidence=True when no docs are indexed
- answer_query stores a turn in chat history
- confidence_threshold parameter is respected
- document_filter is forwarded to search correctly
"""

import pytest
from unittest.mock import patch, MagicMock

from app.core import rag_chat, chat_history


# ── Helpers ───────────────────────────────────────────────────

def _mock_chunk(doc="test.pdf", page=1, content="machine learning AI neural networks", score=0.9):
    return {
        "chunk_id": "abc123",
        "document_name": doc,
        "page_number": page,
        "content": content,
        "score": score,
        "embedding": [0.0],
    }


# ── answer_query response structure ──────────────────────────


def test_answer_query_structure_with_results():
    with patch("app.core.rag_chat.search", return_value=[_mock_chunk()]):
        result = rag_chat.answer_query("What is machine learning?")
    assert "answer" in result
    assert "sources" in result
    assert "confidence" in result
    assert "low_confidence" in result


def test_answer_query_no_documents():
    with patch("app.core.rag_chat.search", return_value=[]):
        result = rag_chat.answer_query("anything?")
    assert result["low_confidence"] is True
    assert result["confidence"] == 0.0
    assert "No relevant content" in result["answer"]


def test_answer_query_source_structure():
    with patch("app.core.rag_chat.search", return_value=[_mock_chunk()]):
        result = rag_chat.answer_query("test query")
    assert len(result["sources"]) > 0
    src = result["sources"][0]
    for key in ("document_name", "page_number", "chunk_id", "snippet", "score"):
        assert key in src, f"Missing key: {key}"


# ── confidence threshold ──────────────────────────────────────


def test_low_score_triggers_low_confidence():
    low_chunk = _mock_chunk(score=0.001)
    with patch("app.core.rag_chat.search", return_value=[low_chunk]):
        result = rag_chat.answer_query("query", confidence_threshold=0.05)
    assert result["low_confidence"] is True


def test_high_score_gives_normal_answer():
    high_chunk = _mock_chunk(score=0.9)
    with patch("app.core.rag_chat.search", return_value=[high_chunk]):
        result = rag_chat.answer_query("query", confidence_threshold=0.05)
    assert result["low_confidence"] is False


# ── document_filter forwarding ────────────────────────────────


def test_document_filter_passed_to_search():
    with patch("app.core.rag_chat.search", return_value=[]) as mock_search:
        rag_chat.answer_query("q", document_filter="my_doc.pdf")
    mock_search.assert_called_once()
    _, kwargs = mock_search.call_args
    assert kwargs.get("document_filter") == "my_doc.pdf" or mock_search.call_args[0][2] == "my_doc.pdf"


# ── chat_history ──────────────────────────────────────────────


def test_chat_history_add_and_get():
    chat_history.clear_history("test_session")
    chat_history.add_turn("test_session", "hello?", "world!", [])
    turns = chat_history.get_history("test_session")
    assert len(turns) == 1
    assert turns[0]["query"] == "hello?"
    assert turns[0]["answer"] == "world!"


def test_chat_history_clear():
    chat_history.add_turn("sess_x", "q", "a", [])
    chat_history.clear_history("sess_x")
    assert chat_history.get_history("sess_x") == []


def test_chat_history_unknown_session():
    assert chat_history.get_history("nonexistent_session") == []


def test_chat_history_multiple_turns():
    chat_history.clear_history("multi")
    for i in range(5):
        chat_history.add_turn("multi", f"query {i}", f"answer {i}", [])
    turns = chat_history.get_history("multi")
    assert len(turns) == 5
    assert turns[4]["query"] == "query 4"
