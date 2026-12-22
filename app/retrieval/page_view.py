"""
Show a PDF page with the cited sentence (or figure / table) highlighted.

A citation stores the file, the page and the quoted text. To show WHERE on the page that
text is, the page's own words are matched against the quote:

  * the page is read word by word with its positions (PyMuPDF "words");
  * both the page words and the quote are normalised (case, punctuation, ligatures, and a
    word the PDF broke over two lines such as "con-" + "troversy");
  * difflib finds the runs of words they share, in order. Runs of 3+ words are kept, so a
    common word such as "the" elsewhere on the page is never highlighted on its own;
  * the matched words are merged per line into rectangles and drawn as a highlight.

The quote may continue on the next page (a chunk can cross a page break), or the chunk's
page may be off by one, so the neighbouring pages are tried when the match is weak.

For a figure or table chunk the region itself is known (it is stored with the chunk), so
that rectangle is outlined instead. A scanned page has no text layer: it is shown without
a highlight, and the caller is told so.
"""
import difflib
import re
import unicodedata
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import fitz  # PyMuPDF

MIN_RUN        = 3       # shortest run of shared words that counts as a match
GOOD_COVERAGE  = 0.6     # share of the quote found on a page that needs no neighbour check
MAX_QUOTE_CHARS = 3000
HIGHLIGHT      = (1.0, 0.85, 0.0)      # yellow
FIGURE_OUTLINE = (1.0, 0.55, 0.0)      # orange


@dataclass
class PageView:
    png: bytes
    page_number: int          # the page actually shown (may be a neighbour of the asked one)
    mode: str                 # "text" | "region" | "none"
    coverage: float           # share of the quote's words found and highlighted (text mode)
    note: str = ""


_NON_WORD = re.compile(r"[^0-9a-z]+")


def _norm(word: str) -> str:
    return _NON_WORD.sub("", unicodedata.normalize("NFKC", word).casefold())


def _quote_tokens(quote: str) -> List[str]:
    quote = (quote or "")[:MAX_QUOTE_CHARS].replace("…", " ")
    # the same line-break repair as the page words: "con- troversy" -> "controversy"
    quote = re.sub(r"(\w)-\s+([a-z])", r"\1\2", quote)
    return [t for t in (_norm(w) for w in quote.split()) if t]


def _page_words(page: fitz.Page) -> Tuple[List[str], List[fitz.Rect], List[Tuple[int, int]]]:
    """Normalised words of a page, their rectangles and (block, line) ids, with line-break
    hyphenation joined: "con-" at a line end + "troversy" becomes one word "controversy"."""
    raw = page.get_text("words", sort=True)
    tokens: List[str] = []
    rects: List[fitz.Rect] = []
    lines: List[Tuple[int, int]] = []
    i = 0
    while i < len(raw):
        x0, y0, x1, y1, word, block, line = raw[i][:7]
        rect = fitz.Rect(x0, y0, x1, y1)
        if word.endswith("-") and i + 1 < len(raw) and raw[i + 1][4][:1].islower() \
                and (raw[i + 1][5], raw[i + 1][6]) != (block, line):
            nxt = raw[i + 1]
            token = _norm(word[:-1] + nxt[4])
            if token:
                # one token, two rectangles (end of this line + start of the next)
                tokens.append(token); rects.append(rect); lines.append((block, line))
                tokens.append("");    rects.append(fitz.Rect(nxt[:4])); lines.append((nxt[5], nxt[6]))
            i += 2
            continue
        token = _norm(word)
        if token:
            tokens.append(token); rects.append(rect); lines.append((block, line))
        i += 1
    return tokens, rects, lines


def match_quote(page: fitz.Page, quote: str) -> Tuple[List[fitz.Rect], float]:
    """Rectangles (one per line) covering the quote on this page, and the share of the
    quote's words that were found there (0..1)."""
    q = _quote_tokens(quote)
    if not q:
        return [], 0.0
    tokens, rects, lines = _page_words(page)
    if not tokens:
        return [], 0.0

    # Hyphen-joined words carry an empty partner token (its second rectangle); match on the
    # real tokens only, then add the partner back so both halves are highlighted.
    real = [i for i, t in enumerate(tokens) if t]
    seq = [tokens[i] for i in real]
    sm = difflib.SequenceMatcher(None, seq, q, autojunk=False)
    min_run = MIN_RUN if len(q) >= MIN_RUN else len(q)
    hit: List[int] = []
    found = 0
    for a, b, size in sm.get_matching_blocks():
        if size >= min_run:
            found += size
            hit.extend(real[a:a + size])
    if not hit:
        return [], 0.0

    # Fill small gaps between matched runs (a word the model changed, a footnote mark),
    # so the highlight reads as one passage instead of fragments.
    hit.sort()
    filled = set(hit)
    for x, y in zip(hit, hit[1:]):
        if 1 < y - x <= 4:
            filled.update(range(x, y))
    for i in list(filled):
        if i + 1 < len(tokens) and tokens[i + 1] == "":
            filled.add(i + 1)

    # One rectangle per text line
    by_line: dict = {}
    for i in sorted(filled):
        key = lines[i]
        by_line[key] = by_line[key] | rects[i] if key in by_line else fitz.Rect(rects[i])
    return list(by_line.values()), min(1.0, found / len(q))


def _render(page: fitz.Page, zoom: float) -> bytes:
    return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), annots=True, alpha=False).tobytes("png")


def _parse_bbox(bbox: Optional[str]) -> Optional[fitz.Rect]:
    if not bbox:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in bbox.split(","))
    except ValueError:
        return None
    rect = fitz.Rect(x0, y0, x1, y1)
    return None if rect.is_empty else rect


def render_page_view(pdf_path: str, page_number: int, quote: str = "",
                     bbox: Optional[str] = None, zoom: float = 1.5) -> PageView:
    """
    The page as a PNG with the quote (or the `bbox` region) highlighted.

    page_number is 1-based. Raises ValueError if the page does not exist.
    """
    zoom = max(0.6, min(float(zoom), 3.0))
    doc = fitz.open(pdf_path)
    try:
        if not 1 <= page_number <= len(doc):
            raise ValueError(f"page {page_number} is outside 1..{len(doc)}")

        region = _parse_bbox(bbox)
        if region is not None:
            page = doc[page_number - 1]
            region = region & page.rect
            pad = 4
            annot = page.add_rect_annot(fitz.Rect(region.x0 - pad, region.y0 - pad,
                                                  region.x1 + pad, region.y1 + pad))
            annot.set_colors(stroke=FIGURE_OUTLINE, fill=HIGHLIGHT)
            annot.set_border(width=2.5)
            annot.set_opacity(0.35)
            annot.update()
            return PageView(_render(page, zoom), page_number, "region", 1.0)

        if not _quote_tokens(quote):
            page = doc[page_number - 1]
            return PageView(_render(page, zoom), page_number, "none", 0.0)

        # The asked page first; its neighbours only if the match there is weak
        order: Sequence[int] = [page_number] + [p for p in (page_number + 1, page_number - 1)
                                                if 1 <= p <= len(doc)]
        best = (page_number, [], 0.0)
        for p in order:
            rects, coverage = match_quote(doc[p - 1], quote)
            if coverage > best[2]:
                best = (p, rects, coverage)
            if p == page_number and coverage >= GOOD_COVERAGE:
                break

        p, rects, coverage = best
        page = doc[p - 1]
        if not rects:
            note = ("This page is a scanned image, so the sentence cannot be marked."
                    if not page.get_text("words") else
                    "The exact sentence could not be located on this page.")
            return PageView(_render(page, zoom), p, "none", 0.0, note)

        annot = page.add_highlight_annot(rects)
        annot.set_colors(stroke=HIGHLIGHT)
        annot.update()
        return PageView(_render(page, zoom), p, "text", coverage)
    finally:
        doc.close()
