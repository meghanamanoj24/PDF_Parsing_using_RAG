"""
Native-Python text cleaning: whitespace collapsing, line-wrap joining,
duplicate header/footer removal. No NLP libraries used.
"""

import re
from typing import List, Dict


def _collapse_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _join_wrapped_lines(text: str) -> str:
    lines = text.split("\n")
    joined: List[str] = []
    buffer = ""
    sentence_end = re.compile(r"[.!?:;\"')\]]$")

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if buffer:
                joined.append(buffer)
                buffer = ""
            joined.append("")
            continue

        buffer = f"{buffer} {stripped}" if buffer else stripped

        if sentence_end.search(stripped) or len(stripped) < 3:
            joined.append(buffer)
            buffer = ""

    if buffer:
        joined.append(buffer)

    return "\n".join(joined)


def _remove_repeated_headers_footers(pages: List[Dict]) -> List[Dict]:
    if len(pages) < 3:
        return pages

    line_counts: Dict[str, int] = {}
    for p in pages:
        first_last = set()
        lines = [l.strip() for l in p["text"].split("\n") if l.strip()]
        if lines:
            first_last.add(lines[0])
            first_last.add(lines[-1])
        for l in first_last:
            line_counts[l] = line_counts.get(l, 0) + 1

    threshold = max(3, int(len(pages) * 0.6))
    repeated = {l for l, c in line_counts.items() if c >= threshold}

    cleaned_pages = []
    for p in pages:
        lines = p["text"].split("\n")
        filtered = [l for l in lines if l.strip() not in repeated]
        cleaned_pages.append({**p, "text": "\n".join(filtered)})

    return cleaned_pages


def clean_document(pages: List[Dict]) -> List[Dict]:
    pages = _remove_repeated_headers_footers(pages)
    cleaned = []
    for p in pages:
        text = _join_wrapped_lines(p["text"])
        text = _collapse_whitespace(text)
        cleaned.append({**p, "text": text})
    return cleaned