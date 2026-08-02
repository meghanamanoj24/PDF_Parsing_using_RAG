"""
FAISS Vector Store with per-document index persistence (Item 5).

Storage layout:
    data/storage/<doc_hash>/index.faiss   — FAISS vectors
    data/storage/<doc_hash>/metadata.json — chunks + document info

This eliminates the single shared index and means:
- Re-uploading the same PDF is detected by checking if the hash directory exists.
- Deleting a document simply removes its directory (no costly index rebuild).
- Searching across multiple documents merges their indexes on the fly.

Item 8 (multi-document) is automatically supported: search() loads and
merges only the relevant per-document indexes.
"""

import json
import hashlib
import numpy as np
import faiss
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.config import STORAGE_DIR, EMBEDDING_DIM
from app.core.embeddings import embed_text, embed_image
from app.core.logger import get_logger, log_stage

logger = get_logger("vector_store")


# ── Per-document helpers ──────────────────────────────────────────────────────

def _doc_dir(file_hash: str) -> Path:
    """Return the storage directory for a given document hash."""
    return STORAGE_DIR / file_hash


def _index_path(file_hash: str) -> Path:
    return _doc_dir(file_hash) / "index.faiss"


def _meta_path(file_hash: str) -> Path:
    return _doc_dir(file_hash) / "metadata.json"


def _load_doc_index(file_hash: str) -> Tuple[faiss.IndexFlatIP, Dict]:
    """Load a per-document FAISS index and its metadata."""
    idx_path = _index_path(file_hash)
    meta_path = _meta_path(file_hash)
    if idx_path.exists() and meta_path.exists():
        index = faiss.read_index(str(idx_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return index, meta
    # Empty index
    return faiss.IndexFlatIP(EMBEDDING_DIM), {"document": {}, "chunks": []}


def _save_doc_index(
    file_hash: str,
    index: faiss.IndexFlatIP,
    meta: Dict,
) -> None:
    """Persist a per-document FAISS index and its metadata to disk."""
    doc_dir = _doc_dir(file_hash)
    doc_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(_index_path(file_hash)))
    with open(_meta_path(file_hash), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def _all_hashes() -> List[str]:
    """Return the file hashes of all indexed documents."""
    return [p.name for p in STORAGE_DIR.iterdir() if p.is_dir()]


# ── Public API ────────────────────────────────────────────────────────────────

def compute_file_hash(file_path: Path) -> str:
    """SHA-256 hash of a file's content — used as the storage key."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            hasher.update(block)
    return hasher.hexdigest()


def is_duplicate(file_hash: str) -> Optional[str]:
    """
    Return the document name if *file_hash* is already indexed, else None.
    """
    doc_dir = _doc_dir(file_hash)
    if doc_dir.exists():
        meta_path = _meta_path(file_hash)
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return meta.get("document", {}).get("document_name")
    return None


def add_document(document_name: str, file_hash: str, doc_metadata: Dict) -> None:
    """Register a document's metadata before adding its chunks."""
    _, meta = _load_doc_index(file_hash)
    meta["document"] = {"document_name": document_name, "file_hash": file_hash, **doc_metadata}
    _save_doc_index(file_hash, faiss.IndexFlatIP(EMBEDDING_DIM), meta)


def add_chunks(chunks: List[Dict], file_hash: str) -> None:
    """Embed and index all chunks for a document (Item 5)."""
    if not chunks:
        return

    with log_stage(logger, f"add_chunks(hash={file_hash[:8]}…)"):
        index, meta = _load_doc_index(file_hash)

        vectors = []
        for chunk in chunks:
            if chunk.get("content_type") == "image":
                vec = embed_image(chunk["content"])
            else:
                vec = embed_text(chunk["content"])

            vectors.append(vec)
            # Strip the heavy base64 payload from the stored metadata to save
            # disk space; keep a thumbnail reference instead (Item 6).
            stored_chunk = {k: v for k, v in chunk.items() if k != "content"}
            if chunk.get("content_type") == "image":
                # Keep the full base64 for thumbnail rendering in the UI (Item 6)
                stored_chunk["content"] = chunk["content"]
            else:
                stored_chunk["content"] = chunk["content"]
            meta["chunks"].append(stored_chunk)

        vectors_np = np.array(vectors, dtype=np.float32)
        index.add(vectors_np)
        _save_doc_index(file_hash, index, meta)

    logger.info(
        f"Indexed {len(chunks)} chunks for hash={file_hash[:8]}… "
        f"(index now has {index.ntotal} vectors)."
    )


def delete_document(document_name: str) -> None:
    """Remove all data for a document by deleting its storage directory."""
    import shutil
    for h in _all_hashes():
        dup = is_duplicate(h)
        if dup == document_name:
            shutil.rmtree(_doc_dir(h), ignore_errors=True)
            logger.info(f"Deleted document '{document_name}' (hash={h[:8]}…).")
            return
    logger.warning(f"delete_document: '{document_name}' not found.")


def list_documents() -> Dict:
    """Return a dict of {document_name: metadata} for all indexed documents."""
    docs = {}
    for h in _all_hashes():
        meta_path = _meta_path(h)
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            doc = meta.get("document", {})
            name = doc.get("document_name")
            if name:
                docs[name] = doc
    return docs


def search(
    query: str,
    top_k: int,
    document_filter: Optional[str] = None,
) -> List[Dict]:
    """
    Embed *query* with CLIP and retrieve the top-K most similar chunks.

    If *document_filter* is set, only that document's index is searched.
    Otherwise all per-document indexes are merged for a cross-document search.

    Returns chunks sorted by descending similarity score.
    """
    with log_stage(logger, "search"):
        query_vector = embed_text(query)
        query_np = np.array([query_vector], dtype=np.float32)

        all_hashes = _all_hashes()
        if not all_hashes:
            return []

        results: List[Dict] = []

        for h in all_hashes:
            index, meta = _load_doc_index(h)
            if index.ntotal == 0:
                continue

            doc_name = meta.get("document", {}).get("document_name", "")
            if document_filter and doc_name != document_filter:
                continue

            k = min(top_k, index.ntotal)
            scores, indices = index.search(query_np, k)

            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:
                    continue
                chunk = meta["chunks"][idx]
                results.append({**chunk, "score": float(score)})

        # Sort by score descending and return top-K
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]