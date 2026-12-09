"""
PDF text and mathematical formula extractor for MathIR (Week 8).
Course: SC203 - Scientific Method (APCS - HCMUS)
Research Group 2: Mathematical Information Retrieval (MathIR)

Supports multiple PDF backends with automatic fallback:
  1. PyMuPDF (`fitz`) — fastest, preserves reading order well
  2. `pdfplumber` — structured text extraction
  3. `pypdf` — pure-Python zero-native-dependency fallback

Includes automated PDF quality filtering to reject:
  - Scanned/image-only PDFs (empty text layer)
  - Custom-font math corruption (e.g., `/H9268` glyph tokens, MathType PUA `\uf000-\uf0ff`)
  - Legacy Vietnamese non-Unicode encodings (VNI / TCVN3) and character duplication noise
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .dataset_loader import UNICODE_MATH_MAP
from .formula_sampler import tag_formula_features


# Extended Unicode math normalization tailored for LaTeX-compiled PDFs
PDF_EXTRA_UNICODE_MAP = {
    "−": "-",
    "–": "-",
    "—": "-",
    "∗": "*",
    "⋅": r"\cdot ",
    "∙": r"\cdot ",
    "⋯": r"\cdots ",
    "···": r"\cdots ",
    "…": r"\ldots ",
    "−→": r"\to ",
    "→": r"\to ",
    "⇒": r"\Rightarrow ",
    "⇔": r"\Leftrightarrow ",
    "ℕ": r"\mathbb{N}",
    "ℤ": r"\mathbb{Z}",
    "ℚ": r"\mathbb{Q}",
    "ℝ": r"\mathbb{R}",
    "ℂ": r"\mathbb{C}",
    "ρ": r"\rho ",
    "ε": r"\epsilon ",
    "δ": r"\delta ",
    "µ": r"\mu ",
    "μ": r"\mu ",
    "θ": r"\theta ",
    "λ": r"\lambda ",
    "π": r"\pi ",
    "α": r"\alpha ",
    "β": r"\beta ",
    "γ": r"\gamma ",
    "∞": r"\infty ",
}

# Multi-line PDF matrix/brace delimiter fragments that clutter extracted text
MATRIX_GLYPH_PATTERN = re.compile(r"[\u239b-\u23b3\u23a1-\u23ad\u239c\u239d\u239f\u23a0\uf8eb-\uf8fe]")

# Legacy non-Unicode Vietnamese (VNI / TCVN3) suspicious glyphs in Vietnamese documents
LEGACY_ENCODING_CHARS = set("¶¹÷¡§¯çî¤º¼£¥³Ô¶ªÜ­¸µëÕÖØø")

# MathType Private Use Area characters
PUA_PATTERN = re.compile(r"[\uf000-\uf0ff]")

# Custom font glyph escape pattern seen in some commercial PDFs (e.g., Stewart Calculus)
CUSTOM_GLYPH_PATTERN = re.compile(r"/H\d{4}")

# Character duplication noise (e.g., "VVaannHHooaa CChhuuyyêênn")
DUPLICATE_CHAR_PATTERN = re.compile(r"(?:([A-Za-zÀ-ỹ])\1){3,}")

# Structural markers for splitting textbooks / problem sets into clean searchable chunks
CHUNK_BOUNDARY_PATTERN = re.compile(
    r"(?=(?:^|\n)\s*(?:"
    r"Bài\s+(?:toán|tập)\s+\d+(?:\.\d+)*|"
    r"Ví\s+dụ\s+\d+(?:\.\d+)*|"
    r"Định\s+l[ýí]\s+\d+(?:\.\d+)*|"
    r"Bổ\s+đề\s+\d+(?:\.\d+)*|"
    r"Dạng\s+(?:bài\s*)?\d*[:.]|"
    r"\d+\.\d+\s+(?:Example|Definition|Theorem|Lemma|Corollary|Proposition|Exercise)|"
    r"(?:Example|Definition|Theorem|Lemma|Corollary|Exercise|Problem)\s+\d+(?:\.\d+)*"
    r"))",
    re.IGNORECASE,
)

# Heuristic detecting whether a text chunk contains genuine mathematical content
MATH_SIGNAL_PATTERN = re.compile(
    r"(?:[=<>≤≥≠±∑∏∫]|\\(?:frac|le|ge|neq|sum|int|lim|sin|cos|tan|sqrt|to|infty|mathbb|cdot|alpha|beta|lambda|rho)"
    r"|\b(?:lim|sin|cos|tan|det|dim|rank|span|ker|log|ln)\b"
    r"|[a-zA-Z]\s*\^\s*[\d{a-zA-Z\-]|[a-zA-Z]_\d|\b[uvxfg]\s*\(\s*[nxty])"
)


@dataclass
class PageQualityReport:
    """Quality diagnostics for one extracted PDF page."""

    page_num: int
    char_count: int
    is_usable: bool
    reason: str = "ok"


@dataclass
class PDFQualitySummary:
    """Aggregated quality assessment for an entire PDF file."""

    filename: str
    path: str
    total_pages: int
    sampled_pages: int
    usable_sample_pages: int
    is_usable: bool
    reason: str
    backend: str


def detect_pdf_backend() -> str:
    """Returns the highest-priority installed PDF backend: 'pymupdf', 'pdfplumber', or 'pypdf'."""
    try:
        import fitz  # noqa: F401
        return "pymupdf"
    except ImportError:
        pass
    try:
        import pdfplumber  # noqa: F401
        return "pdfplumber"
    except ImportError:
        pass
    try:
        import pypdf  # noqa: F401
        return "pypdf"
    except ImportError:
        pass
    raise ImportError(
        "No PDF backend installed. Install one of: `pip install pymupdf`, `pdfplumber`, or `pypdf`."
    )


def normalize_pdf_math_text(raw_text: str) -> str:
    """Cleans raw text extracted from a LaTeX-compiled PDF into search-ready text/LaTeX.

    Steps:
      1. NFKC normalization (converts ligatures such as 'ﬁ' -> 'fi', 'ﬀ' -> 'ff').
      2. Removes broken multi-line matrix bracket glyph fragments.
      3. Maps Unicode math symbols (≤, ≥, ∑, ∞, ℝ, →, ...) to standard LaTeX macros.
      4. Collapses irregular PDF line wraps and excess whitespace while preserving paragraphs.
    """
    if not raw_text:
        return ""

    # 1. Remove multi-line matrix bracket fragments before NFKC
    text = MATRIX_GLYPH_PATTERN.sub(" ", raw_text)

    # 2. Map blackboard-bold set symbols before NFKC (NFKC collapses ℝ -> R, ℕ -> N, etc.)
    for uchar, macro in (("ℕ", r"\mathbb{N}"), ("ℤ", r"\mathbb{Z}"), ("ℚ", r"\mathbb{Q}"), ("ℝ", r"\mathbb{R}"), ("ℂ", r"\mathbb{C}")):
        if uchar in text:
            text = text.replace(uchar, macro)

    # 3. NFKC normalization fixes ligatures (ﬁ, ﬂ, ﬀ) and compatibility glyphs
    text = unicodedata.normalize("NFKC", text)

    # 4. Map remaining Unicode math symbols to canonical LaTeX commands
    for uchar, macro in PDF_EXTRA_UNICODE_MAP.items():
        if uchar in text:
            text = text.replace(uchar, macro)
    for uchar, macro in UNICODE_MATH_MAP.items():
        if uchar in text:
            text = text.replace(uchar, macro)

    # 4. Rejoin hyphenated line breaks and normalize whitespace per line
    text = re.sub(r"-\s*\n\s*", "", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    cleaned_lines = [ln for ln in lines if ln]
    return "\n".join(cleaned_lines)


def assess_page_quality(raw_text: str, page_num: int = 1) -> PageQualityReport:
    """Evaluates whether an extracted PDF page has clean, usable text and math."""
    stripped = (raw_text or "").strip()
    n_chars = len(stripped)

    if n_chars < 40:
        return PageQualityReport(page_num, n_chars, False, "empty_or_scanned")

    # Check custom-font math encoding corruption (e.g., /H9268)
    if len(CUSTOM_GLYPH_PATTERN.findall(stripped)) >= 2:
        return PageQualityReport(page_num, n_chars, False, "custom_math_font_glyphs")

    # Check MathType Private Use Area corruption
    pua_hits = len(PUA_PATTERN.findall(stripped))
    if pua_hits >= 5 or (pua_hits / max(1, n_chars)) > 0.01:
        return PageQualityReport(page_num, n_chars, False, "mathtype_pua_corruption")

    # Check doubled-character extraction artifact
    if len(DUPLICATE_CHAR_PATTERN.findall(stripped)) >= 3:
        return PageQualityReport(page_num, n_chars, False, "duplicated_char_artifact")

    # Check legacy non-Unicode Vietnamese encoding (VNI / TCVN3)
    legacy_hits = sum(1 for ch in stripped if ch in LEGACY_ENCODING_CHARS)
    if legacy_hits >= 8 and (legacy_hits / max(1, n_chars)) > 0.015:
        return PageQualityReport(page_num, n_chars, False, "legacy_vni_tcvn3_encoding")

    return PageQualityReport(page_num, n_chars, True, "ok")


def read_pdf_pages(pdf_path: str, backend: Optional[str] = None) -> Tuple[List[str], str]:
    """Reads all pages of a PDF file using the chosen (or best available) backend."""
    chosen = backend or detect_pdf_backend()

    if chosen == "pymupdf":
        import fitz

        pages: List[str] = []
        with fitz.open(pdf_path) as doc:
            for page in doc:
                pages.append(page.get_text("text") or "")
        return pages, chosen

    if chosen == "pdfplumber":
        import pdfplumber

        pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
        return pages, chosen

    if chosen == "pypdf":
        from pypdf import PdfReader

        reader = PdfReader(pdf_path)
        pages = [(page.extract_text() or "") for page in reader.pages]
        return pages, chosen

    raise ValueError(f"Unsupported PDF backend: {chosen}")


def assess_pdf_quality(
    pdf_path: str,
    backend: Optional[str] = None,
    sample_count: int = 6,
) -> PDFQualitySummary:
    """Fast quality check on sampled pages before committing to full extraction."""
    chosen = backend or detect_pdf_backend()
    filename = os.path.basename(pdf_path)

    if chosen == "pymupdf":
        import fitz

        with fitz.open(pdf_path) as doc:
            total_pages = len(doc)
            idxs = _pick_sample_indices(total_pages, sample_count)
            sample_texts = [(i + 1, doc[i].get_text("text") or "") for i in idxs]
    elif chosen == "pdfplumber":
        import pdfplumber

        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            idxs = _pick_sample_indices(total_pages, sample_count)
            sample_texts = [(i + 1, pdf.pages[i].extract_text() or "") for i in idxs]
    else:
        from pypdf import PdfReader

        reader = PdfReader(pdf_path)
        total_pages = len(reader.pages)
        idxs = _pick_sample_indices(total_pages, sample_count)
        sample_texts = [(i + 1, reader.pages[i].extract_text() or "") for i in idxs]

    reports = [assess_page_quality(txt, pno) for pno, txt in sample_texts]
    usable = sum(1 for r in reports if r.is_usable)

    if not reports or usable == 0:
        reasons = sorted({r.reason for r in reports if not r.is_usable})
        return PDFQualitySummary(
            filename=filename,
            path=pdf_path,
            total_pages=total_pages,
            sampled_pages=len(reports),
            usable_sample_pages=0,
            is_usable=False,
            reason=",".join(reasons) or "unusable",
            backend=chosen,
        )

    ratio = usable / len(reports)
    is_usable = ratio >= 0.5
    bad_reasons = sorted({r.reason for r in reports if not r.is_usable})
    reason = "ok" if is_usable else ",".join(bad_reasons)

    return PDFQualitySummary(
        filename=filename,
        path=pdf_path,
        total_pages=total_pages,
        sampled_pages=len(reports),
        usable_sample_pages=usable,
        is_usable=is_usable,
        reason=reason,
        backend=chosen,
    )


def _pick_sample_indices(total_pages: int, sample_count: int) -> List[int]:
    if total_pages <= 0:
        return []
    if total_pages <= sample_count:
        return list(range(total_pages))
    # Skip cover/TOC pages (first ~5%) when sampling large textbooks
    start = min(2, total_pages - 1)
    end = max(start, int(total_pages * 0.85))
    step = max(1, (end - start) // max(1, sample_count - 1))
    idxs = sorted(set(min(total_pages - 1, start + k * step) for k in range(sample_count)))
    return idxs


def split_page_into_chunks(
    normalized_text: str,
    max_chunk_chars: int = 500,
    min_chunk_chars: int = 35,
) -> List[str]:
    """Splits a cleaned page into focused mathematical problem/theorem/paragraph chunks."""
    if not normalized_text or len(normalized_text) < min_chunk_chars:
        return []

    # First try splitting by explicit problem/theorem/example headings
    raw_sections = [s.strip() for s in CHUNK_BOUNDARY_PATTERN.split(normalized_text) if s.strip()]
    if not raw_sections:
        raw_sections = [normalized_text]

    chunks: List[str] = []
    for sec in raw_sections:
        # Collapse internal newlines to spaces for clean single-line JSONL records
        flat = re.sub(r"\s+", " ", sec).strip()
        if len(flat) < min_chunk_chars:
            continue
        if len(flat) <= max_chunk_chars:
            chunks.append(flat)
            continue

        # Split long sections cleanly on sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", flat)
        buf = ""
        for sent in sentences:
            if not sent:
                continue
            if len(buf) + len(sent) + 1 <= max_chunk_chars:
                buf = f"{buf} {sent}".strip()
            else:
                if len(buf) >= min_chunk_chars:
                    chunks.append(buf)
                # Handle single oversized sentence gracefully
                if len(sent) > max_chunk_chars:
                    chunks.append(sent[:max_chunk_chars].strip())
                    buf = ""
                else:
                    buf = sent
        if len(buf) >= min_chunk_chars:
            chunks.append(buf)

    return chunks


def extract_pdf_records(
    pdf_path: str,
    backend: Optional[str] = None,
    require_math_signal: bool = True,
    max_chunk_chars: int = 500,
    max_pages: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extracts searchable JSONL records from a single PDF file.

    Each record strictly follows the Week 8 contract:
        {
            "doc_id": "Hefferon.pdf#page=26#c1",
            "source_file": "Hefferon.pdf",
            "page": 26,
            "latex": "<normalized math/problem snippet>",
            "text": "<same cleaned text for display>",
            "tags": ["equality", ...]
        }
    """
    filename = os.path.basename(pdf_path)
    pages, used_backend = read_pdf_pages(pdf_path, backend=backend)

    if max_pages is not None and max_pages > 0:
        pages = pages[:max_pages]

    records: List[Dict[str, Any]] = []
    skipped_pages = 0
    seen_chunks = set()

    for page_idx, raw_page in enumerate(pages, start=1):
        qual = assess_page_quality(raw_page, page_num=page_idx)
        if not qual.is_usable:
            skipped_pages += 1
            continue

        norm = normalize_pdf_math_text(raw_page)
        chunks = split_page_into_chunks(norm, max_chunk_chars=max_chunk_chars)

        chunk_num = 0
        for chunk in chunks:
            if require_math_signal and not MATH_SIGNAL_PATTERN.search(chunk):
                continue
            dedup_key = chunk.lower()
            if dedup_key in seen_chunks:
                continue
            seen_chunks.add(dedup_key)
            chunk_num += 1

            doc_id = (
                f"{filename}#page={page_idx}"
                if chunk_num == 1 and len(chunks) == 1
                else f"{filename}#page={page_idx}#c{chunk_num}"
            )
            tags = tag_formula_features(chunk)
            records.append(
                {
                    "doc_id": doc_id,
                    "source_file": filename,
                    "page": page_idx,
                    "latex": chunk,
                    "text": chunk,
                    "tags": tags,
                }
            )

    stats = {
        "filename": filename,
        "backend": used_backend,
        "pages_processed": len(pages),
        "pages_skipped": skipped_pages,
        "records_extracted": len(records),
    }
    return records, stats
