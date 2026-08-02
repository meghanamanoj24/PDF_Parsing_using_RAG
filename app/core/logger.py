"""
Structured logger for the Multimodal RAG pipeline.
Provides a timing context manager so slow stages are easily identifiable.
"""

import logging
import time
from contextlib import contextmanager

# Configure root logger once
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger scoped to the RAG pipeline."""
    return logging.getLogger(f"rag.{name}")


@contextmanager
def log_stage(logger: logging.Logger, stage: str):
    """
    Context manager that logs the start, end, and elapsed time of a pipeline stage.

    Usage:
        with log_stage(logger, "embedding"):
            embed_text(chunk)
    """
    logger.info(f"[START] {stage}")
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(f"[END]   {stage} — {elapsed_ms:.1f}ms")
