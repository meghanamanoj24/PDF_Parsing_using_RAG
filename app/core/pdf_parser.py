"""
PDF parsing module using PyMuPDF (fitz).

Item 2: OCR Fallback
    If a page has fewer than OCR_TEXT_THRESHOLD characters of native text,
    render the page to a high-DPI pixmap and run pytesseract OCR on it.
    OCR-derived pages are tagged with {"source": "ocr"}.

Item 3: Image Noise Filter
    Discard images that are too small (< MIN_IMAGE_DIM px in either dimension),
    have extreme aspect ratios (< MIN_ASPECT or > MAX_ASPECT), or are near-
    duplicates of an image already seen on the current document (via phash).
"""

import base64
import io
import logging
from pathlib import Path
from typing import Any, Dict, List

import fitz  # PyMuPDF
from PIL import Image

from app.core.logger import get_logger, log_stage

logger = get_logger("pdf_parser")

# ── OCR settings (Item 2) ─────────────────────────────────────────────────────
OCR_TEXT_THRESHOLD = 20   # chars; pages with fewer chars trigger OCR
OCR_DPI = 200             # render resolution for OCR

# ── Image noise filter settings (Item 3) ─────────────────────────────────────
MIN_IMAGE_DIM = 100       # minimum width AND height in pixels
MIN_ASPECT = 0.1          # minimum width/height ratio
MAX_ASPECT = 10.0         # maximum width/height ratio
PHASH_HAMMING_THRESHOLD = 5  # Hamming distance for "near-duplicate"

# ── Try to import optional dependencies ──────────────────────────────────────
try:
    import pytesseract
    _OCR_AVAILABLE = True
except ImportError:
    _OCR_AVAILABLE = False
    logger.warning("pytesseract not installed — OCR fallback disabled.")

try:
    import imagehash
    _IMAGEHASH_AVAILABLE = True
except ImportError:
    _IMAGEHASH_AVAILABLE = False
    logger.warning("imagehash not installed — perceptual deduplication disabled.")


# ── Custom Exceptions ─────────────────────────────────────────────────────────

class PDFParsingError(Exception):
    pass

class PasswordProtectedError(PDFParsingError):
    pass

class CorruptedPDFError(PDFParsingError):
    pass

class EmptyDocumentError(PDFParsingError):
    pass


# ── Internal helpers ──────────────────────────────────────────────────────────

def _is_valid_image(pil_img: Image.Image) -> bool:
    """Return True if the image passes the size and aspect-ratio filters."""
    w, h = pil_img.width, pil_img.height
    if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
        return False
    aspect = w / h if h > 0 else 0
    if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
        return False
    return True


def _ocr_page(page: fitz.Page) -> str:
    """Render a PDF page to an image and run OCR. Returns extracted text."""
    if not _OCR_AVAILABLE:
        return ""
    try:
        mat = fitz.Matrix(OCR_DPI / 72, OCR_DPI / 72)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        text = pytesseract.image_to_string(img, config="--psm 3")
        return text.strip()
    except Exception as exc:
        logger.warning(f"OCR failed on page {page.number + 1}: {exc}")
        return ""


# ── Public API ────────────────────────────────────────────────────────────────

def parse_pdf(file_path: Path) -> Dict[str, Any]:
    """
    Parse a PDF file and return structured page data with text and images.

    Returns:
        {
          "title": str,
          "metadata": dict,
          "num_pages": int,
          "pages": [
            {
              "page_number": int,
              "text": str,
              "source": "native" | "ocr",    # Item 2
              "images": [ { base64, width, height, format, image_id } ]
            }
          ]
        }
    """
    try:
        doc = fitz.open(str(file_path))
    except Exception as e:
        raise CorruptedPDFError(f"Could not read PDF: {e}")

    if doc.is_encrypted:
        raise PasswordProtectedError("PDF is password-protected.")

    if len(doc) == 0:
        raise EmptyDocumentError("PDF contains no pages.")

    pages: List[Dict] = []
    # Per-document phash set for deduplication (Item 3)
    seen_phashes: List = []

    with log_stage(logger, f"parse_pdf({file_path.name})"):
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)

            # ── 1. Extract native text ──────────────────────────────────────
            text = page.get_text("text") or ""
            text_source = "native"

            # ── 2. OCR fallback (Item 2) ────────────────────────────────────
            if len(text.strip()) < OCR_TEXT_THRESHOLD:
                logger.info(
                    f"Page {page_num + 1}: sparse native text "
                    f"({len(text.strip())} chars) — attempting OCR."
                )
                ocr_text = _ocr_page(page)
                if ocr_text:
                    text = ocr_text
                    text_source = "ocr"
                    logger.info(
                        f"Page {page_num + 1}: OCR recovered "
                        f"{len(ocr_text)} chars."
                    )

            # ── 3. Extract and filter images (Items 2 & 3) ──────────────────
            images_base64 = []
            for img_index, img in enumerate(page.get_images(full=True)):
                xref = img[0]
                try:
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]

                    pil_img = Image.open(io.BytesIO(image_bytes))

                    # Size and aspect-ratio filter (Item 3)
                    if not _is_valid_image(pil_img):
                        logger.debug(
                            f"Page {page_num + 1}, img {img_index + 1}: "
                            f"skipped (size {pil_img.width}x{pil_img.height})."
                        )
                        continue

                    # Perceptual hash deduplication (Item 3)
                    if _IMAGEHASH_AVAILABLE:
                        phash = imagehash.phash(pil_img.convert("RGB"))
                        is_dup = any(
                            abs(phash - seen) <= PHASH_HAMMING_THRESHOLD
                            for seen in seen_phashes
                        )
                        if is_dup:
                            logger.debug(
                                f"Page {page_num + 1}, img {img_index + 1}: "
                                "skipped as near-duplicate."
                            )
                            continue
                        seen_phashes.append(phash)

                    # Encode to base64
                    buffered = io.BytesIO()
                    fmt = pil_img.format or "PNG"
                    pil_img.save(buffered, format=fmt)
                    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

                    images_base64.append({
                        "image_id": f"page_{page_num + 1}_img_{img_index + 1}",
                        "base64": img_str,
                        "width": pil_img.width,
                        "height": pil_img.height,
                        "format": fmt,
                    })

                except Exception as e:
                    logger.warning(
                        f"Error processing image {img_index} on page "
                        f"{page_num + 1}: {e}"
                    )

            pages.append({
                "page_number": page_num + 1,
                "text": text,
                "source": text_source,
                "images": images_base64,
            })

    if all(not p["text"].strip() and not p["images"] for p in pages):
        raise EmptyDocumentError("No extractable text or images found.")

    meta = doc.metadata or {}
    title = meta.get("title") or file_path.stem
    metadata = {
        "author": meta.get("author"),
        "creation_date": meta.get("creationDate"),
        "producer": meta.get("producer"),
    }

    doc.close()

    return {
        "title": title,
        "metadata": metadata,
        "num_pages": len(pages),
        "pages": pages,
    }