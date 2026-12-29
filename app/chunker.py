"""Heading-aware text chunker for English and Arabic Markdown/text documents."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    chunk_id: str
    source: str
    section: str
    language: str
    text: str


def detect_language(text: str) -> str:
    """Detect whether text is primarily Arabic or English."""
    arabic_chars = len(re.findall(r"[\u0600-\u06FF]", text))
    latin_chars = len(re.findall(r"[A-Za-z]", text))
    if arabic_chars > latin_chars:
        return "ar"
    return "en"


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown document by ## headings, preserving section title."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_title = "General"
    buffer: list[str] = []

    for line in lines:
        heading_match = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
        if heading_match:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_title, body))
                buffer = []
            current_title = heading_match.group(2).strip()
        else:
            buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_title, body))

    if not sections and text.strip():
        return [("General", text.strip())]
    return sections


def chunk_document(
    text: str,
    source: str,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
    use_headings: bool = True,
) -> list[Chunk]:
    """Chunk a document into overlapping passages with metadata."""
    chunks: list[Chunk] = []
    sections = _split_into_sections(text) if use_headings else [("Full Document", text.strip())]
    idx = 0

    for section_title, body in sections:
        if len(body) <= chunk_size:
            idx += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{source}::chunk_{idx}",
                    source=source,
                    section=section_title,
                    language=detect_language(body),
                    text=f"{section_title}: {body}" if use_headings else body,
                )
            )
            continue

        start = 0
        step = max(chunk_size - chunk_overlap, 50)
        while start < len(body):
            piece = body[start : start + chunk_size].strip()
            if piece:
                idx += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{source}::chunk_{idx}",
                        source=source,
                        section=section_title,
                        language=detect_language(piece),
                        text=f"{section_title}: {piece}" if use_headings else piece,
                    )
                )
            if start + chunk_size >= len(body):
                break
            start += step

    return chunks
