"""
Printed page and slide numbers.

The number printed on a page is often not its position in the PDF: a book starts counting
after its front matter (Pearl's page 1 is the PDF's page 23), and a slide deck numbers its
slides, not its pages (title and section slides have no number, and an animation shows the
same slide on several pages: LPCMCI's slide 10 is PDF pages 21-24). A question about
"slide 10" or "page 20" means the printed number, so it is worked out once per document:

  1. the PDF's own page labels, when it has them (books usually do), else
  2. a number standing alone in the top or bottom margin of the page (slide decks).

Margin numbers are kept only when enough pages have one and they mostly go up, so a stray
number on a page (a chart axis, a list) cannot be mistaken for a page number.

Stored on the document as JSON {"pdf page": printed number}; "{}" means "looked, none found".
"""
import json
import re
from typing import Dict, List, Optional

import fitz

_LONE_NUMBER = re.compile(r"^\s*(\d{1,4})\s*$")
MARGIN = 0.12          # top / bottom share of the page where a page number sits
MIN_SHARE = 0.4        # at least this share of pages must have a margin number
MIN_RISING = 0.8       # and this share of the steps between them must not go down


def _from_labels(pdf: fitz.Document) -> Dict[int, int]:
    try:
        if not pdf.get_page_labels():
            return {}
    except Exception:
        return {}
    out: Dict[int, int] = {}
    for i, page in enumerate(pdf):
        label = (page.get_label() or "").strip()
        if label.isdigit():                     # "ix", "Cover1", "452a" are not page numbers
            out[i + 1] = int(label)
    return out


def margin_number(page: fitz.Page) -> Optional[int]:
    """The number standing alone nearest the top or bottom edge of the page, if any."""
    height = page.rect.height or 1
    best, best_edge = None, MARGIN
    for block in page.get_text("blocks"):
        m = _LONE_NUMBER.match(block[4] or "")
        if not m:
            continue
        edge = min(block[3] / height, 1 - block[1] / height)   # distance to the nearer edge
        if edge < best_edge:
            best, best_edge = int(m.group(1)), edge
    return best


def _from_margins(pdf: fitz.Document) -> Dict[int, int]:
    found = {}
    for i, page in enumerate(pdf):
        n = margin_number(page)
        if n is not None:
            found[i + 1] = n
    if len(found) < max(2, MIN_SHARE * len(pdf)):
        return {}
    values = [found[p] for p in sorted(found)]
    rising = sum(b >= a for a, b in zip(values, values[1:]))
    if rising < MIN_RISING * (len(values) - 1):
        return {}
    return found


def printed_numbers(pdf_path: str) -> Dict[int, int]:
    """{pdf page: printed number} for the pages that show one ({} when none can be trusted)."""
    with fitz.open(pdf_path) as pdf:
        return _from_labels(pdf) or _from_margins(pdf)


def to_json(numbers: Dict[int, int]) -> str:
    return json.dumps({str(page): n for page, n in sorted(numbers.items())})


def _load(stored: Optional[str]) -> Dict[int, int]:
    try:
        return {int(page): int(n) for page, n in json.loads(stored or "{}").items()}
    except (ValueError, TypeError, AttributeError):
        return {}


def pdf_pages_for(stored: Optional[str], printed: int) -> List[int]:
    """The PDF pages that show this printed number (several for an animated slide)."""
    return sorted(page for page, n in _load(stored).items() if n == printed)


def printed_of(stored: Optional[str], pdf_page: int) -> Optional[int]:
    """The number printed on this PDF page, if it shows one."""
    return _load(stored).get(pdf_page)
