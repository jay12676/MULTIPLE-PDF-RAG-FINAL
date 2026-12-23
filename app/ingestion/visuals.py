"""
Tables, charts and pictures inside PDFs.

Plain text extraction loses most of what a table or a chart says: a table comes out as a
stream of cell values with no columns, and a chart comes out as a few axis labels. This
module turns them into text the search and the model can use, each as its OWN chunk that
remembers where on the page it is (so a citation can outline it):

Tables
  PyMuPDF finds ruled tables. Each one becomes a Markdown table (header row, | columns |),
  split into parts of TABLE_ROWS_PER_CHUNK rows with the header repeated, so the model can
  read a column and the answer can show a real table.

Figures (charts, diagrams, photos, slide visuals)
  Candidates are the page's pictures and its clusters of vector drawings (most charts and
  diagrams in PDFs are drawn, not pasted as images). Tiny ones (logos, rules, icons) are
  skipped. When visuals cover most of a page (a slide), the whole page is read as one.
  Each figure is cropped and:
    1. described by an image-reading model (settings.VISION_MODEL) that reports the chart
       type, labels, key numbers and the takeaway; at most settings.MAX_VISION_FIGURES per
       document, the largest first, so the AI quota stays bounded;
    2. otherwise (over the budget, model unavailable, daily limit) its text is read with
       Tesseract OCR, which is free and local;
    3. a nearby "Figure 3: ..." caption is always added.
  A picture the model calls decorative, or one with no caption and no readable text, is dropped.
"""
import base64
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, List, Optional

import fitz  # PyMuPDF

from app.config import settings

logger = logging.getLogger(__name__)

MIN_FIGURE_AREA     = 0.04    # share of the page a figure must cover
MIN_FIGURE_SIDE     = 50      # points; smaller is an icon or a rule
SLIDE_COVERAGE      = 0.45    # visuals covering this much of a page: read the whole page
MAX_FIGURES_PER_PAGE = 4
MAX_DRAWINGS        = 4000    # pages with more vector paths than this are skipped (too slow)
TABLE_ROWS_PER_CHUNK = 30
CAPTION_GAP         = 60      # points between a figure and its caption
JOIN_GAP            = 24      # points: drawn pieces this close belong to one figure (bars of a chart are
                              # often spaced about a bar width apart)
THIN                = 3       # points: a drawing this thin is a line (underline, rule), not a shape
VISION_WORKERS      = 2       # the image model's per-minute token limit is the real bottleneck
CROP_ZOOM           = 2.0
MAX_CROP_PX         = 1100    # longest side sent to the model (image tokens grow with size)
MAX_LIMIT_WAIT      = 150     # seconds one figure may wait out per-minute limits

_CAPTION = re.compile(r"^\s*(fig(?:ure)?|chart|graph|diagram|exhibit|table|plate)\.?\s*[\dIVX]+", re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class VisualItem:
    page_number: int
    kind: str                       # "table" | "figure"
    bbox: tuple                     # (x0, y0, x1, y1) in PDF points
    text: str = ""                  # table: Markdown; figure: filled in by describe_figures()
    caption: str = ""
    area: float = 0.0               # share of the page covered
    whole_page: bool = False
    source: str = ""                # figure: "vision" | "ocr" | "caption"

    @property
    def bbox_str(self) -> str:
        return ",".join(f"{v:.1f}" for v in self.bbox)

    def chunk_text(self) -> str:
        """The text stored, embedded and shown for this item."""
        label = "Table" if self.kind == "table" else ("Slide visual" if self.whole_page else "Figure")
        head = f"[{label} on page {self.page_number}]"
        if self.caption:
            head += f" {self.caption}"
        return f"{head}\n{self.text}".strip()


OCR_PREFIX = "Text in the figure:"


def figure_quality(chunk_text: str) -> str:
    """
    How a stored figure chunk was read, from its text (see VisualItem.chunk_text):
      "vision"  described by the image model (good)
      "ocr"     only the words inside the picture (weak: no meaning of the chart)
      "caption" only its caption (weak)
    """
    body = chunk_text.split("\n", 1)[1].strip() if "\n" in chunk_text else ""
    if not body:
        return "caption"
    return "ocr" if body.startswith(OCR_PREFIX) else "vision"


def same_region(a: tuple, b: tuple, min_overlap: float = 0.7) -> bool:
    """Do two boxes (x0, y0, x1, y1) mark the same figure? (overlap / union >= min_overlap)"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return union > 0 and inter / union >= min_overlap


# ── Finding tables and figures (runs inside the parser's worker threads) ─────

def _cell(value) -> str:
    return re.sub(r"\s+", " ", str(value)).strip().replace("|", "/") if value is not None else ""


def table_to_markdown_parts(rows: List[list], rows_per_part: int = TABLE_ROWS_PER_CHUNK) -> List[str]:
    """A table (list of rows) as one or more Markdown tables, header repeated in each part."""
    rows = [[_cell(c) for c in row] for row in rows if row and any(_cell(c) for c in row)]
    if len(rows) < 2:
        return []
    width = max(len(r) for r in rows)
    if width < 2:
        return []
    rows = [r + [""] * (width - len(r)) for r in rows]
    # Table detection often adds "ghost" columns that are empty in every row: drop them
    keep = [c for c in range(width) if any(r[c] for r in rows)]
    if len(keep) < 2:
        return []
    rows = [[r[c] for c in keep] for r in rows]
    width = len(keep)
    header, body = rows[0], rows[1:]
    head = "| " + " | ".join(h or " " for h in header) + " |\n|" + "---|" * width
    parts = []
    for i in range(0, len(body), rows_per_part):
        lines = ["| " + " | ".join(r) + " |" for r in body[i:i + rows_per_part]]
        parts.append(head + "\n" + "\n".join(lines))
    return parts


def _caption_near(page: fitz.Page, rect: fitz.Rect, blocks: list) -> str:
    """A "Figure 2: ..." / "Table 1 ..." line just below or above the region."""
    best, best_gap = "", CAPTION_GAP + 1
    for b in blocks:
        x0, y0, x1, y1, text = b[:5]
        text = (text or "").strip()
        if not text or not _CAPTION.match(text):
            continue
        if min(x1, rect.x1) - max(x0, rect.x0) <= 0:          # no horizontal overlap
            continue
        gap = y0 - rect.y1 if y0 >= rect.y1 else (rect.y0 - y1 if y1 <= rect.y0 else 0)
        if 0 <= gap < best_gap:
            best, best_gap = text, gap
    return re.sub(r"\s+", " ", best)[:300]


def _merge(rects: List[fitz.Rect], gap: float = JOIN_GAP) -> List[fitz.Rect]:
    """Join regions that overlap or lie within `gap` points of each other: a chart drawn as
    separate bars, or a diagram drawn as separate boxes, is one figure."""
    rects = [fitz.Rect(r) for r in rects]
    changed = True
    while changed:
        changed = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                a, b = rects[i], rects[j]
                grown = fitz.Rect(a.x0 - gap, a.y0 - gap, a.x1 + gap, a.y1 + gap)
                if not (grown & b).is_empty:
                    rects[i] = a | b
                    del rects[j]
                    changed = True
                    break
            if changed:
                break
    return rects


def find_visuals(page: fitz.Page, page_number: int, is_scanned: bool = False,
                 drawings: Optional[list] = None) -> List[VisualItem]:
    """Tables and figure regions on one page (no AI calls here)."""
    items: List[VisualItem] = []
    page_rect = page.rect
    page_area = page_rect.get_area() or 1
    if drawings is None:
        try:
            drawings = page.get_drawings()
        except Exception:
            drawings = []
    try:
        blocks = page.get_text("blocks")
    except Exception:
        blocks = []

    # Tables (only possible where there are ruled lines)
    table_rects: List[fitz.Rect] = []
    if drawings:
        try:
            for table in page.find_tables().tables:
                rect = fitz.Rect(table.bbox)
                parts = table_to_markdown_parts(table.extract())
                if not parts:
                    continue
                table_rects.append(rect)
                caption = _caption_near(page, rect, blocks)
                for part in parts:
                    items.append(VisualItem(page_number, "table", tuple(rect), part, caption,
                                            rect.get_area() / page_area))
        except Exception as e:
            logger.warning(f"[visuals] table detection failed on page {page_number}: {e}")

    if is_scanned:
        return items          # the whole page is one picture, already read by OCR

    # Figure candidates: pictures + clusters of vector drawings
    candidates: List[fitz.Rect] = []
    try:
        for info in page.get_image_info():
            candidates.append(fitz.Rect(info["bbox"]) & page_rect)
    except Exception:
        pass
    if drawings and len(drawings) <= MAX_DRAWINGS:
        try:
            candidates.extend(fitz.Rect(r) & page_rect for r in page.cluster_drawings(drawings=drawings))
        except Exception:
            pass

    def big_enough(r: fitz.Rect) -> bool:
        return (not r.is_empty and r.width >= MIN_FIGURE_SIDE and r.height >= MIN_FIGURE_SIDE
                and r.get_area() / page_area >= MIN_FIGURE_AREA)

    def is_table(r: fitz.Rect) -> bool:
        # mostly made of a table (its border lines), or mostly covering one
        return any((fitz.Rect(r) & t).get_area() > 0.5 * min(r.get_area(), t.get_area())
                   for t in table_rects)

    # Join nearby pieces first, then judge the size: each bar of a chart is small on its own.
    # Thin lines (underlines, rules, table borders) are left out, so they cannot chain
    # across a text page into one big false "figure".
    shapes = [r for r in candidates
              if not r.is_empty and r.width > THIN and r.height > THIN and not is_table(r)]
    merged = [r for r in _merge(shapes) if big_enough(r) and not is_table(r)]
    # A picture or frame covering (almost) the whole page is a background on a text page,
    # but on a page with little text (an image-only slide) it IS the content.
    figures = [r for r in merged if r.get_area() / page_area < 0.95]
    full_page = len(merged) > len(figures)
    if not figures and full_page and len(page.get_text("words")) < 150:
        figures = [fitz.Rect(page_rect)]
    if not figures:
        return items

    covered = sum(r.get_area() for r in figures) / page_area
    if covered >= SLIDE_COVERAGE or len(figures) > MAX_FIGURES_PER_PAGE:
        items.append(VisualItem(page_number, "figure", tuple(page_rect), area=1.0, whole_page=True))
        return items

    for r in sorted(figures, key=lambda r: r.get_area(), reverse=True)[:MAX_FIGURES_PER_PAGE]:
        items.append(VisualItem(page_number, "figure", tuple(r),
                                caption=_caption_near(page, r, blocks),
                                area=r.get_area() / page_area))
    return items


# ── Describing figures (after parsing; may call the image model) ─────────────

_VISION_PROMPT = """This image is {what} from page {page} of the PDF "{filename}".{caption}
Describe what it shows so that someone who cannot see it can answer questions about it:
- what kind of visual it is (bar chart, line chart, table, diagram, flowchart, photo, ...);
- its title, axis labels, legend and the important labels;
- the key numbers and values, exactly as shown, and the trend or comparison they make;
- the main takeaway in one sentence.
Only state what is visible. Use 3-8 short sentences, no preamble.
If it is only decorative (a logo, a background, a stock photo with no information), answer exactly: DECORATIVE"""


# The image model's daily limit, shared by the worker (which hits it) and the API (which tells
# the user). Kept in Redis because they are separate processes. It is cleared by the next
# picture the model describes, and expires by itself after VISION_LIMIT_NOTICE_SECONDS.
VISION_LIMIT_KEY = "vision:daily_limit_at"
VISION_LIMIT_NOTICE_SECONDS = 12 * 3600


def _redis():
    import redis
    return redis.Redis.from_url(settings.REDIS_URL, socket_timeout=2, socket_connect_timeout=2)


def mark_vision_daily_limit() -> None:
    try:
        _redis().set(VISION_LIMIT_KEY, str(time.time()), ex=VISION_LIMIT_NOTICE_SECONDS)
    except Exception as e:                       # a notice only: never break the reading
        logger.warning(f"[visuals] could not record the image model's daily limit: {e}")


def clear_vision_daily_limit() -> None:
    try:
        _redis().delete(VISION_LIMIT_KEY)
    except Exception:
        pass


def vision_limit_status() -> dict:
    """{"daily_limit": bool, "since": unix time or None}: has the image model used up its day?"""
    try:
        raw = _redis().get(VISION_LIMIT_KEY)
    except Exception:
        return {"daily_limit": False, "since": None}
    if not raw:
        return {"daily_limit": False, "since": None}
    try:
        return {"daily_limit": True, "since": float(raw)}
    except ValueError:
        return {"daily_limit": True, "since": None}


class _VisionUnavailable(Exception):
    """Stop using the image model for this document (daily limit, model missing, auth)."""


def _crop_png(doc: fitz.Document, item: VisualItem) -> bytes:
    page = doc[item.page_number - 1]
    clip = fitz.Rect(item.bbox) & page.rect
    zoom = CROP_ZOOM
    # keep crops a sensible size for the model: fewer pixels, fewer image tokens
    longest = max(clip.width, clip.height) * zoom
    if longest > MAX_CROP_PX:
        zoom *= MAX_CROP_PX / longest
    return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False).tobytes("png")


def _vision_describe(png: bytes, item: VisualItem, filename: str, client) -> str:
    what = "a whole slide / page" if item.whole_page else "a figure"
    caption = f'\nIts caption reads: "{item.caption}"' if item.caption else ""
    prompt = _VISION_PROMPT.format(what=what, page=item.page_number, filename=filename, caption=caption)
    from app.reasoning.contradiction_graph import _retry_after_seconds
    errors, waited = 0, 0.0
    while True:
        try:
            resp = client.chat.completions.create(
                model=settings.VISION_MODEL,
                temperature=0,
                max_tokens=500,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {
                        "url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                ]}],
            )
            return _THINK.sub("", resp.choices[0].message.content or "").strip()
        except Exception as e:
            msg = str(e)
            low = msg.lower()
            if "per day" in low or "(rpd)" in low or "(tpd)" in low:
                mark_vision_daily_limit()
                raise _VisionUnavailable("daily limit reached") from e
            if "model_not_found" in low or "does not exist" in low or "401" in msg or "invalid api key" in low:
                raise _VisionUnavailable(msg[:120]) from e
            if "rate_limit" in low or "429" in msg:
                # A per-minute limit (about 7,000 image tokens a minute on the free tier):
                # wait the time the service asks for, within a budget per figure.
                wait = _retry_after_seconds(msg) or 5.0
                if wait > 65 or waited + wait > MAX_LIMIT_WAIT:
                    raise _VisionUnavailable(f"rate limit: would wait {wait:.0f}s") from e
                time.sleep(wait + 0.5)
                waited += wait + 0.5
                continue
            errors += 1
            if errors >= 3:
                raise
            time.sleep(1.5 * errors)


def _ocr_text(png: bytes) -> str:
    try:
        from app.ingestion.pdf_parser import _TESSERACT_PATH
        if not _TESSERACT_PATH:
            return ""
        import io
        import pytesseract
        from PIL import Image
        pytesseract.pytesseract.tesseract_cmd = _TESSERACT_PATH
        text = pytesseract.image_to_string(Image.open(io.BytesIO(png)), config="--psm 11")
        words = [w for w in text.split() if len(w) > 1 or w.isdigit()]
        return " ".join(words)
    except Exception as e:
        logger.warning(f"[visuals] OCR of a figure failed: {e}")
        return ""


def describe_figures(pdf_path: str, items: List[VisualItem], filename: str = "",
                     progress: Optional[Callable[[int, int], None]] = None) -> List[VisualItem]:
    """
    Fill in `text` for every figure item and return the ones worth keeping.
    Tables are returned unchanged. Never raises: a figure that cannot be read is dropped.
    """
    tables = [i for i in items if i.kind == "table"]
    figures = [i for i in items if i.kind == "figure"]
    if not figures:
        return tables
    figures = sorted(figures, key=lambda f: (f.whole_page, f.area), reverse=True)[:settings.MAX_FIGURES]
    vision_ids = {id(f) for f in figures[:max(0, settings.MAX_VISION_FIGURES)]} if settings.VISION_MODEL else set()

    client = None
    if vision_ids:
        try:
            from groq import Groq
            client = Groq(api_key=settings.GROQ_API_KEY, max_retries=0)
        except Exception as e:
            logger.warning(f"[visuals] image model client unavailable: {e}")
            vision_ids = set()

    doc = fitz.open(pdf_path)
    try:
        crops = {id(f): _crop_png(doc, f) for f in figures}
    finally:
        doc.close()

    vision_off = {"flag": False}
    vision_ok = {"seen": False}
    done = {"n": 0}

    def read(fig: VisualItem):
        png = crops[id(fig)]
        text, source = "", ""
        if id(fig) in vision_ids and not vision_off["flag"]:
            try:
                text, source = _vision_describe(png, fig, filename, client), "vision"
                if not vision_ok["seen"]:
                    vision_ok["seen"] = True
                    clear_vision_daily_limit()        # the model answers again: drop the notice
            except _VisionUnavailable as e:
                vision_off["flag"] = True
                logger.warning(f"[visuals] image model switched off for this document: {e}")
            except Exception as e:
                logger.warning(f"[visuals] image model failed on page {fig.page_number}: {e}")
        if source == "vision" and text.strip().upper().startswith("DECORATIVE"):
            return None
        if not text:
            ocr = _ocr_text(png)
            if len(ocr.split()) >= 4:
                text, source = f"{OCR_PREFIX} {ocr[:1500]}", "ocr"
        if not text and fig.caption:
            text, source = "", "caption"
        if not text and not fig.caption:
            return None
        fig.text, fig.source = text, source
        done["n"] += 1
        if progress:
            try:
                progress(done["n"], len(figures))
            except Exception:
                pass
        return fig

    with ThreadPoolExecutor(max_workers=VISION_WORKERS) as pool:
        kept = [f for f in pool.map(read, figures) if f is not None]

    n_vision = sum(1 for f in kept if f.source == "vision")
    logger.info(f"[visuals] {filename or pdf_path}: {len(tables)} table part(s), {len(kept)} of "
                f"{len(figures)} figure(s) kept ({n_vision} described by the image model)")
    kept.sort(key=lambda f: (f.page_number, f.bbox[1]))
    return tables + kept
