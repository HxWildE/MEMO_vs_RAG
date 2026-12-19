"""Shared text parsing, Markdown-aware chunking, and BM25 tokenization helpers.

Keeping tokenization in one module guarantees zero skew between `ingest.py`
and `query_rag.py`.
"""

from __future__ import annotations

import re
from typing import Any

# Matches dotted/hyphenated/colon-namespaced identifiers (INC-2025-041, bill:v2:, PD-ATLAS, 48,000)
_COMPOUND_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.:/][a-z0-9]+)+", re.IGNORECASE)
_SIMPLE_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text preserving technical identifiers AND their sub-parts.

    Example: 'INC-2025-041' -> ['inc-2025-041', 'inc', '2025', '041']
    This makes BM25 sharp on both exact code queries and partial matches.
    """
    lowered = text.lower()
    tokens: list[str] = []
    for m in _COMPOUND_TOKEN_RE.finditer(lowered):
        tok = m.group(0)
        tokens.append(tok)
    for m in _SIMPLE_TOKEN_RE.finditer(lowered):
        tokens.append(m.group(0))
    return tokens


def parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML frontmatter block (`--- ... ---`) using stdlib only."""
    if not raw_text.startswith("---"):
        return {}, raw_text.strip()

    lines = raw_text.splitlines()
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break

    if end_idx is None:
        return {}, raw_text.strip()

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        meta[key.strip()] = val.strip().strip('"').strip("'")

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _split_long_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split oversized sections cleanly on paragraph/line boundaries with overlap."""
    if len(text) <= max_chars:
        return [text.strip()]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
        else:
            # Single paragraph exceeds max_chars — slice with sliding window
            step = max(max_chars - overlap, 1)
            for start in range(0, len(para), step):
                part = para[start : start + max_chars].strip()
                if part:
                    chunks.append(part)
            current = ""

    if current:
        chunks.append(current)
    return chunks


def chunk_markdown_document(
    raw_text: str,
    rel_path: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    """Split a Markdown wiki doc into section-aware chunks with metadata headers."""
    meta, body = parse_frontmatter(raw_text)
    norm_path = rel_path.replace("\\", "/")
    doc_id = meta.get("id") or norm_path
    title = meta.get("title") or norm_path
    category = meta.get("category") or (norm_path.split("/")[0] if "/" in norm_path else "general")
    owner_team = meta.get("owner_team", "")
    last_updated = meta.get("last_updated", "")
    status = meta.get("status", "")
    related_docs = meta.get("related_docs", "")

    # Split on level-2 headings (`## `) to keep structured sections intact
    parts = re.split(r"(?m)^(?=##\s+)", body)
    sections: list[tuple[str, str]] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        first_line = cleaned.splitlines()[0].strip()
        if first_line.startswith("## "):
            heading = first_line[3:].strip()
        elif first_line.startswith("# "):
            heading = "Overview"
        else:
            heading = "General"
        sections.append((heading, cleaned))

    chunks: list[dict[str, Any]] = []
    for heading, sec_text in sections:
        # Skip heading-only fragments with no body
        body_lines = sec_text.splitlines()
        if len(body_lines) == 1 and body_lines[0].startswith("#"):
            continue

        pieces = _split_long_text(sec_text, max_chars=chunk_size, overlap=chunk_overlap)
        for piece in pieces:
            idx = len(chunks)
            chunk_id = f"{doc_id}::{idx}"
            header = (
                f"[Doc: {title} | ID: {doc_id} | Path: {norm_path} | "
                f"Category: {category} | Section: {heading} | Updated: {last_updated}]"
            )
            full_text = f"{header}\n{piece}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "title": title,
                    "source_path": norm_path,
                    "category": category,
                    "owner_team": owner_team,
                    "last_updated": last_updated,
                    "status": status,
                    "related_docs": related_docs,
                    "section": heading,
                    "text": full_text,
                    "raw_section_text": piece,
                }
            )

    return chunks
