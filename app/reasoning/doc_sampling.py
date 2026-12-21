"""
Picks a handful of representative passages from ACROSS a whole document.

The timeline used to show the model only the front of each document (title page,
commendations, contents), so every claim came from there. Here we take real body
text from evenly spaced positions instead, skipping front matter, contents pages,
reference lists and index pages.

Pure functions, no database or model calls, so they are easy to test.
"""
import re
from typing import List, Tuple

from app.retrieval.chunk_filter import is_low_value_text

Passage = Tuple[int, str]            # (page_number, text)

LONG_DOC_PAGES = 40                  # documents longer than this have front matter to skip
SKIP_FRONT_FRACTION = 0.05           # ...roughly the first 5% of pages
MIN_WORDS = 25                       # slide titles and captions carry no claim
_NUMBER = re.compile(r"^[\d,.\-–;:()]+$")
# "Pearl, 1999", "Pearl and Verma, 1991" -- an author-year reference
_AUTHOR_YEAR = re.compile(r"\b[A-Z][A-Za-z\-]+(?: and [A-Z][A-Za-z\-]+)?,? (?:19|20)\d{2}[a-z]?\b")


def _is_index_like(text: str) -> bool:
    """Back-of-book index pages are mostly page numbers ("d-separation, 16, 142, 335")."""
    words = text.split()
    if len(words) < 20:
        return False
    return sum(1 for w in words if _NUMBER.match(w)) / len(words) > 0.30


def _is_reference_like(text: str) -> bool:
    """A page tail of a reference list that the stricter retrieval filter lets through."""
    words = text.split()
    hits = len(_AUTHOR_YEAR.findall(text))
    return hits >= 4 and hits / max(len(words), 1) > 0.03


def _clip(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    return cut[: cut.rfind(" ")].rstrip(" ,;:") + "…" if " " in cut else cut + "…"


def sample_passages(rows: List[Passage], k: int = 8, max_chars: int = 450) -> List[Passage]:
    """
    `rows` are (page_number, text) body chunks of one document.
    Returns up to `k` passages in page order, spread evenly from start to end.
    """
    if not rows or k <= 0:
        return []

    ordered = sorted(rows, key=lambda r: r[0])
    max_page = ordered[-1][0]

    # A page that has any reference-list / contents chunk is not body text, even if its
    # other chunks slipped past the filter (a reference list often continues mid-page).
    junk_pages = {page for page, text in ordered if is_low_value_text((text or "").strip())}

    usable: List[Passage] = []
    for page, text in ordered:
        t = (text or "").strip()
        if page in junk_pages or len(t.split()) < MIN_WORDS:
            continue
        if _is_index_like(t) or _is_reference_like(t):
            continue
        usable.append((page, t))
    if not usable:
        return []

    # Long documents open with commendations / contents / preface: start after them,
    # unless that would leave too little to sample from.
    if max_page > LONG_DOC_PAGES:
        cutoff = max(1, int(max_page * SKIP_FRONT_FRACTION))
        body = [r for r in usable if r[0] > cutoff]
        if len(body) >= k:
            usable = body

    if len(usable) <= k:
        picks = usable
    else:
        idx = sorted({round(i * (len(usable) - 1) / (k - 1)) for i in range(k)}) if k > 1 else [len(usable) // 2]
        picks = [usable[i] for i in idx]

    return [(page, _clip(text, max_chars)) for page, text in picks]
