"""
Unit tests for app.core.chunker

Tests cover:
- Basic chunking produces output
- Chunk size is bounded by CHUNK_SIZE
- Overlap produces shared tokens between adjacent chunks
- Empty pages are skipped
- chunk_id and page_number metadata are set correctly
"""

import pytest
from app.core.chunker import chunk_document


SAMPLE_PAGES = [
    {"page_number": 1, "text": " ".join([f"word{i}" for i in range(500)])},
    {"page_number": 2, "text": "Short content here."},
    {"page_number": 3, "text": "   "},   # blank page
]


def test_chunker_produces_chunks():
    chunks = chunk_document("test.pdf", SAMPLE_PAGES)
    assert len(chunks) > 0, "Expected at least one chunk"


def test_each_chunk_has_required_keys():
    chunks = chunk_document("test.pdf", SAMPLE_PAGES)
    for c in chunks:
        assert "chunk_id" in c
        assert "document_name" in c
        assert "page_number" in c
        assert "content" in c


def test_chunk_size_bounded():
    from app.config import CHUNK_SIZE
    chunks = chunk_document("test.pdf", SAMPLE_PAGES)
    for c in chunks:
        words = c["content"].split()
        assert len(words) <= CHUNK_SIZE, (
            f"Chunk has {len(words)} words, exceeds CHUNK_SIZE={CHUNK_SIZE}"
        )


def test_overlap_creates_shared_tokens():
    """Adjacent chunks should share CHUNK_OVERLAP words at the boundary."""
    from app.config import CHUNK_SIZE, CHUNK_OVERLAP
    pages = [{"page_number": 1, "text": " ".join([f"w{i}" for i in range(CHUNK_SIZE * 2)])}]
    chunks = chunk_document("test.pdf", pages)
    assert len(chunks) >= 2, "Expected at least 2 chunks for overlap test"
    words_a = chunks[0]["content"].split()
    words_b = chunks[1]["content"].split()
    # The tail of chunk A should match the head of chunk B
    assert words_a[-CHUNK_OVERLAP:] == words_b[:CHUNK_OVERLAP]


def test_blank_page_skipped():
    pages = [{"page_number": 1, "text": "   "}]
    chunks = chunk_document("blank.pdf", pages)
    assert chunks == [], "Blank page should produce no chunks"


def test_document_name_set_correctly():
    chunks = chunk_document("my_doc.pdf", SAMPLE_PAGES)
    for c in chunks:
        assert c["document_name"] == "my_doc.pdf"


def test_page_number_assigned():
    chunks = chunk_document("test.pdf", SAMPLE_PAGES)
    page_nums = {c["page_number"] for c in chunks}
    # Page 1 and 2 have content, page 3 is blank
    assert 1 in page_nums
    assert 2 in page_nums
    assert 3 not in page_nums


def test_chunk_id_unique():
    chunks = chunk_document("test.pdf", SAMPLE_PAGES)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_ids must be unique"
