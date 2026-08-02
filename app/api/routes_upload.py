import shutil
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List

from app.config import UPLOAD_DIR, TEXT_DIR, MAX_UPLOAD_BYTES
from app.core.pdf_parser import (
    parse_pdf, PDFParsingError, PasswordProtectedError,
    CorruptedPDFError, EmptyDocumentError,
)
from app.core.text_cleaner import clean_document
from app.core.chunker import chunk_document
from app.core import vector_store
from app.core.logger import get_logger, log_stage
from app.models.schemas import UploadResponse

router = APIRouter(prefix="/api/documents", tags=["documents"])
logger = get_logger("routes_upload")


def _process_single_pdf(file_path: Path, original_filename: str) -> UploadResponse:
    # ── File type validation (Item 9) ─────────────────────────────────────────
    if file_path.suffix.lower() != ".pdf":
        return UploadResponse(
            filename=original_filename, status="error",
            message="Unsupported format. Only .pdf files are accepted.",
        )

    # ── File size validation (Item 9) ─────────────────────────────────────────
    file_size = file_path.stat().st_size
    if file_size > MAX_UPLOAD_BYTES:
        size_mb = file_size / (1024 * 1024)
        return UploadResponse(
            filename=original_filename, status="error",
            message=f"File too large: {size_mb:.1f} MB (limit is 50 MB).",
        )

    # ── Duplicate detection (Item 5) ─────────────────────────────────────────
    file_hash = vector_store.compute_file_hash(file_path)
    existing = vector_store.is_duplicate(file_hash)
    if existing:
        return UploadResponse(
            filename=original_filename, status="skipped",
            message=f"Duplicate of already-indexed document '{existing}'.",
        )

    # ── PDF parsing (Items 2 & 3 happen inside parse_pdf) ────────────────────
    with log_stage(logger, f"upload({original_filename})"):
        try:
            parsed = parse_pdf(file_path)
        except PasswordProtectedError:
            return UploadResponse(filename=original_filename, status="error",
                                  message="PDF is password-protected.")
        except EmptyDocumentError:
            return UploadResponse(filename=original_filename, status="error",
                                  message="PDF is empty or has no extractable text.")
        except CorruptedPDFError:
            return UploadResponse(filename=original_filename, status="error",
                                  message="PDF appears to be corrupted.")
        except PDFParsingError as e:
            return UploadResponse(filename=original_filename, status="error", message=str(e))

        cleaned_pages = clean_document(parsed["pages"])

        txt_path = TEXT_DIR / f"{file_path.stem}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            for p in cleaned_pages:
                src_label = f" [{p.get('source','native').upper()}]" if p.get("source") == "ocr" else ""
                f.write(f"\n--- Page {p['page_number']}{src_label} ---\n{p['text']}\n")

        # ── Chunking (Items 1, 2, 4) ─────────────────────────────────────────
        chunks = chunk_document(original_filename, cleaned_pages)

        # ── Index (Item 5 — pass file_hash to per-doc storage) ───────────────
        vector_store.add_document(original_filename, file_hash, {
            "title": parsed["title"],
            "num_pages": parsed["num_pages"],
            "metadata": parsed["metadata"],
            "txt_path": str(txt_path),
        })
        vector_store.add_chunks(chunks, file_hash)

    return UploadResponse(
        filename=original_filename, status="success",
        pages=parsed["num_pages"], chunks_created=len(chunks),
    )


@router.post("/upload", response_model=List[UploadResponse])
async def upload_documents(files: List[UploadFile] = File(...)):
    results = []
    for upload in files:
        # Check size before saving to disk
        content = await upload.read()
        if len(content) > MAX_UPLOAD_BYTES:
            size_mb = len(content) / (1024 * 1024)
            results.append(UploadResponse(
                filename=upload.filename, status="error",
                message=f"File too large: {size_mb:.1f} MB (limit is 50 MB).",
            ))
            continue

        dest = UPLOAD_DIR / upload.filename
        with open(dest, "wb") as buffer:
            buffer.write(content)

        results.append(_process_single_pdf(dest, upload.filename))
    return results


@router.get("/")
async def get_documents():
    return vector_store.list_documents()


@router.delete("/{document_name}")
async def delete_document(document_name: str):
    vector_store.delete_document(document_name)
    return {"status": "deleted", "document_name": document_name}