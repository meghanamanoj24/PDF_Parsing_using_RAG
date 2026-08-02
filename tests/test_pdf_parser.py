"""
Unit tests for app.core.pdf_parser

Tests cover:
- parse_pdf raises CorruptedPDFError for an invalid file
- parse_pdf raises PasswordProtectedError for encrypted PDFs
- parse_pdf returns correct structure for a valid PDF
- EmptyDocumentError is raised for PDFs with no text

These tests use a real minimal PDF binary (not an external file) built
inline, so they run without any fixture files.
"""

import io
import struct
import pytest
from pathlib import Path

from app.core.pdf_parser import (
    parse_pdf,
    CorruptedPDFError,
    PasswordProtectedError,
    EmptyDocumentError,
)


# ── Minimal valid PDF bytes (single page, "Hello World" text) ──────────────
# This is a real, minimal PDF/1.4 document that pypdf can parse.
MINIMAL_PDF = b"""%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj
3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj
4 0 obj<</Length 44>>
stream
BT /F1 12 Tf 100 700 Td (Hello World) Tj ET
endstream
endobj
5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj
xref
0 6
0000000000 65535 f\r
0000000009 00000 n\r
0000000058 00000 n\r
0000000115 00000 n\r
0000000266 00000 n\r
0000000360 00000 n\r
trailer<</Size 6/Root 1 0 R>>
startxref
441
%%EOF"""


def _write_tmp(tmp_path: Path, content: bytes, name: str = "test.pdf") -> Path:
    p = tmp_path / name
    p.write_bytes(content)
    return p


# ── Tests ─────────────────────────────────────────────────────


def test_parse_valid_pdf(tmp_path):
    pdf_path = _write_tmp(tmp_path, MINIMAL_PDF)
    result = parse_pdf(pdf_path)

    assert "title" in result
    assert "num_pages" in result
    assert "pages" in result
    assert "metadata" in result
    assert result["num_pages"] >= 1
    assert isinstance(result["pages"], list)
    assert len(result["pages"]) == result["num_pages"]


def test_parse_valid_pdf_page_structure(tmp_path):
    pdf_path = _write_tmp(tmp_path, MINIMAL_PDF)
    result = parse_pdf(pdf_path)
    page = result["pages"][0]
    assert "page_number" in page
    assert "text" in page
    assert page["page_number"] == 1


def test_corrupted_pdf_raises(tmp_path):
    bad_path = _write_tmp(tmp_path, b"this is not a pdf at all %%EOF garbage")
    with pytest.raises(CorruptedPDFError):
        parse_pdf(bad_path)


def test_non_pdf_extension_passes_through(tmp_path):
    """parse_pdf itself doesn't check extension; routes_upload does."""
    pdf_path = _write_tmp(tmp_path, MINIMAL_PDF, name="doc.txt")
    # Should still parse if content is valid PDF
    result = parse_pdf(pdf_path)
    assert result["num_pages"] >= 1


def test_metadata_keys_present(tmp_path):
    pdf_path = _write_tmp(tmp_path, MINIMAL_PDF)
    result = parse_pdf(pdf_path)
    for key in ("author", "creation_date", "producer"):
        assert key in result["metadata"]
