import fitz  # PyMuPDF
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Generator, List
import logging
import os
import shutil

logger = logging.getLogger(__name__)

# ── OCR engine ──────────────────────────────────────────────────────────────
# Tesseract (fast C++ engine, installed in the Docker image via apt).
# We intentionally do NOT use EasyOCR here — it pulls in PyTorch, which would
# blow the memory budget on a small (2 GB) VPS. Scanned-page text falls back to
# empty if Tesseract is unavailable.

def _find_tesseract() -> str | None:
    """Return tesseract executable path if found, else None."""
    # Check PATH first (Linux/Docker installs it here)
    if shutil.which("tesseract"):
        return shutil.which("tesseract")
    # Common Windows install paths (local dev only)
    for path in [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\LOQ\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
    ]:
        if os.path.exists(path):
            return path
    return None

_TESSERACT_PATH = _find_tesseract()

if _TESSERACT_PATH:
    logger.info(f"[OCR] Using Tesseract: {_TESSERACT_PATH}")
else:
    logger.info("[OCR] Tesseract not found — scanned pages will be skipped (empty text)")


# ── Data class ──────────────────────────────────────────────────────────────

@dataclass
class ParsedPage:
    page_number: int
    text: str
    has_tables: bool
    is_ocr: bool
    word_count: int


# ── Parser ──────────────────────────────────────────────────────────────────

# Number of threads used for parallel page parsing.
# Each thread processes one page independently (render + OCR if needed).
# Keep at 4 to avoid overwhelming CPU on EasyOCR; Tesseract is thread-safe.
_PARSE_WORKERS = 4


class PDFParser:
    """
    Streams a PDF page-by-page.
    Handles digital PDFs (direct text) and scanned/image PDFs (OCR fallback).
    Uses Tesseract if installed (fast), otherwise EasyOCR (no install needed).

    Pages are processed in parallel using a thread pool — this gives a
    significant speedup for mixed PDFs where some pages need OCR and
    others can be extracted directly.
    """

    MIN_CHARS_FOR_DIGITAL = 50

    def parse(self, pdf_path: str) -> List[ParsedPage]:
        """
        Parse all pages in parallel and return them in correct page order.
        Uses ThreadPoolExecutor so CPU-bound OCR pages don't block each other.
        """
        doc = fitz.open(pdf_path)
        total = len(doc)
        doc.close()
        if total == 0:
            return []

        results: List[ParsedPage] = [None] * total  # type: ignore

        def _parse_batch(indices: List[int]) -> List[tuple]:
            # Open the file ONCE per worker thread (fitz.Document is not
            # thread-safe, so threads can't share a handle). Opening a large PDF
            # costs ~0.7s, so re-opening it for every page used to dominate
            # the whole ingest time.
            out = []
            _doc = fitz.open(pdf_path)
            try:
                for i in indices:
                    try:
                        out.append((i, self._process_page(_doc[i], i + 1)))
                    except Exception as e:
                        logger.warning(f"[pdf_parser] page {i+1} failed: {e}")
                        # Blank page so indexing doesn't skip the slot
                        out.append((i, ParsedPage(
                            page_number=i + 1, text="", has_tables=False,
                            is_ocr=False, word_count=0,
                        )))
            finally:
                _doc.close()
            return out

        workers = max(1, min(_PARSE_WORKERS, total))
        # Strided split keeps the load balanced (OCR / table pages are clustered)
        batches = [list(range(w, total, workers)) for w in range(workers)]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch_result in pool.map(_parse_batch, batches):
                for idx, parsed in batch_result:
                    results[idx] = parsed

        return results

    def validate(self, pdf_path: str) -> tuple[bool, str]:
        if not os.path.exists(pdf_path):
            return False, "File not found"
        try:
            doc = fitz.open(pdf_path)
            count = len(doc)
            doc.close()
        except Exception as e:
            return False, f"Cannot open PDF: {e}"
        if count == 0:
            return False, "PDF has 0 pages"
        return True, f"Valid PDF — {count} pages"

    def get_page_count(self, pdf_path: str) -> int:
        doc = fitz.open(pdf_path)
        n = len(doc)
        doc.close()
        return n

    # ── Private helpers ──────────────────────────────────────────────────

    def _process_page(self, page: fitz.Page, page_number: int) -> ParsedPage:
        text = page.get_text("text").strip()
        is_ocr = False

        if len(text) < self.MIN_CHARS_FOR_DIGITAL:
            logger.info(f"[pdf_parser] Page {page_number}: running OCR")
            text = self._ocr_page(page, page_number)
            is_ocr = True

        has_tables, table_text = self._extract_tables(page)
        if has_tables:
            text = text + "\n\n" + table_text

        return ParsedPage(
            page_number=page_number,
            text=text.strip(),
            has_tables=has_tables,
            is_ocr=is_ocr,
            word_count=len(text.split()),
        )

    def _ocr_page(self, page: fitz.Page, page_number: int) -> str:
        """Render page to image and OCR it with Tesseract (if available)."""
        if not _TESSERACT_PATH:
            return ""
        try:
            return self._ocr_tesseract(page)
        except Exception as e:
            logger.warning(f"[pdf_parser] OCR page {page_number} failed: {e}")
            return ""

    def _ocr_tesseract(self, page: fitz.Page) -> str:
        """Fast path: use Tesseract (C++ engine, ~1s/page)."""
        import pytesseract
        from PIL import Image
        pytesseract.pytesseract.tesseract_cmd = _TESSERACT_PATH

        # 2x zoom = ~150 dpi, good quality for printed text
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return pytesseract.image_to_string(img, config="--psm 6")

    def _extract_tables(self, page: fitz.Page) -> tuple[bool, str]:
        try:
            # find_tables() works from ruled lines / rectangles. A page with no
            # vector drawings cannot contain such a table, and the detection is
            # the slowest per-page step, so skip those pages.
            if not page.get_drawings():
                return False, ""
            tables = page.find_tables()
            if not tables.tables:
                return False, ""
            rows = []
            for table in tables.tables:
                for row in table.extract():
                    rows.append(" | ".join(str(c).strip() if c else "" for c in row))
            return True, "\n".join(rows)
        except Exception as e:
            logger.warning(f"[pdf_parser] Table extraction failed: {e}")
            return False, ""
