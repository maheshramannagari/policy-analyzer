"""PyMuPDF PDF text extraction and overlapping semantic chunking for PolicyMind AI.

Extracts text page-by-page while preserving exact 1-indexed page numbers and
detected section headings, then splits into clean overlapping chunks suitable
for local Sentence Transformers embeddings on an 8 GB RAM Windows 11 laptop.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_NUMBERED_RE = re.compile(
    r"^(?:Section\s+)?\d+(?:\.\d+)*[\.\):]?\s+[A-Z][A-Za-z0-9 &,/()-]{2,90}$"
)
HEADING_CAPS_RE = re.compile(r"^[A-Z][A-Z0-9 &,/()-]{4,75}$")


@dataclass
class ExtractedPage:
    """Single extracted PDF page with detected primary heading."""

    page_number: int
    heading: str
    text: str


@dataclass
class PolicyChunk:
    """Overlapping text chunk ready for embedding and persistent vector indexing."""

    chunk_index: int
    page_number: int
    section_heading: str
    content: str
    token_estimate: int


def _normalize_whitespace(raw: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.replace("\r\n", "\n").split("\n")]
    cleaned: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                cleaned.append("")
        else:
            blank_run = 0
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def _detect_heading(text: str, fallback: str) -> str:
    """Detect the most prominent section heading near the top of a page or block."""
    for line in text.split("\n")[:12]:
        candidate = line.strip()
        if len(candidate) < 4 or len(candidate) > 95:
            continue
        if candidate.lower().startswith("page "):
            continue
        if HEADING_NUMBERED_RE.match(candidate) or HEADING_CAPS_RE.match(candidate):
            return candidate
    return fallback


def extract_pdf_pages(pdf_path: Path) -> list[ExtractedPage]:
    """Extract text page-by-page using PyMuPDF (fitz), preserving page numbers & headings."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF (pymupdf) is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path.name}")

    pages: list[ExtractedPage] = []
    current_heading = "General Policy Overview"

    doc = fitz.open(str(pdf_path))
    try:
        if doc.is_encrypted:
            raise ValueError("Encrypted or password-protected PDFs cannot be indexed. Upload an unlocked PDF.")
        if doc.page_count == 0:
            raise ValueError("The uploaded PDF contains zero pages.")

        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            raw_text = page.get_text("text") or ""
            normalized = _normalize_whitespace(raw_text)
            if not normalized:
                continue
            detected = _detect_heading(normalized, current_heading)
            current_heading = detected
            pages.append(
                ExtractedPage(
                    page_number=idx + 1,
                    heading=detected,
                    text=normalized,
                )
            )
    finally:
        doc.close()

    if not pages:
        raise ValueError(
            "No selectable text could be extracted from this PDF. Ensure the file is not an image-only scan."
        )

    return pages


def chunk_extracted_pages(
    pages: list[ExtractedPage],
    chunk_size: int = 900,
    chunk_overlap: int = 160,
) -> list[PolicyChunk]:
    """Split extracted PDF pages into overlapping chunks while preserving page & section headings."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[PolicyChunk] = []
    chunk_index = 0

    for page in pages:
        active_heading = page.heading
        paragraphs = [p.strip() for p in page.text.split("\n\n") if p.strip()]
        buffer = ""

        def flush_chunk(chunk_text: str, heading: str) -> None:
            nonlocal chunk_index
            cleaned = chunk_text.strip()
            if not cleaned:
                return
            token_estimate = max(1, len(cleaned.split()))
            chunks.append(
                PolicyChunk(
                    chunk_index=chunk_index,
                    page_number=page.page_number,
                    section_heading=heading,
                    content=cleaned,
                    token_estimate=token_estimate,
                )
            )
            chunk_index += 1

        for para in paragraphs:
            first_line = para.split("\n", 1)[0].strip()
            if HEADING_NUMBERED_RE.match(first_line) or HEADING_CAPS_RE.match(first_line):
                if buffer.strip():
                    flush_chunk(buffer, active_heading)
                    buffer = ""
                active_heading = first_line

            candidate = f"{buffer}\n\n{para}".strip() if buffer else para
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                if buffer.strip():
                    flush_chunk(buffer, active_heading)
                    tail = buffer[-chunk_overlap:].strip()
                    buffer = f"{tail}\n\n{para}".strip() if tail else para
                else:
                    # Single paragraph exceeds chunk_size — slide cleanly over word boundaries
                    start = 0
                    while start < len(para):
                        end = min(len(para), start + chunk_size)
                        if end < len(para):
                            space_idx = para.rfind(" ", start, end)
                            if space_idx > start + int(chunk_size * 0.6):
                                end = space_idx
                        flush_chunk(para[start:end], active_heading)
                        if end >= len(para):
                            break
                        start = max(end - chunk_overlap, start + 1)
                    buffer = ""

        if buffer.strip():
            flush_chunk(buffer, active_heading)

    return chunks
