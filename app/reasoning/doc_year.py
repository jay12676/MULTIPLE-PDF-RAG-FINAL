"""
Work out a document's publication year from the document itself.

Why this exists: the timeline used to ask the LLM for the year after showing it a
few hundred characters, and told it to fall back to the upload date. That gave
unreliable answers (the model guessing, or a made-up 2026 for a 2009 book).

This is deterministic, explainable, and has no LLM or database dependency, so it
can be unit-tested on its own. It reads the signals a human would:

    strong   copyright / publication notices ("(c) Author 2021", "Second edition 2009"),
             a dated line on the first pages ("25 Jun 2021"), the file name ("Pearl_2009_x.pdf")
    weak     other years on the first pages (most frequent wins)
    fallback the PDF's own creation date (often the SCAN date, so flagged as unreliable)

It deliberately ignores years that are NOT the publication year: reprint years
("8th printing 2008"), third-party credits ("Copyright 1995, with permission from
..."), and award years ("Lakatos Award for 2001").

The result says where the year came from and quotes the evidence, so the UI can show it.
"""
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

EARLY_PAGES = 2      # title / copyright / first-slide area: strongest evidence
SCAN_PAGES  = 10     # beyond this, years are far more likely to be citations
WEAK_PAGES  = 3      # loose years are only trusted on the very first pages

# weights
W_COPYRIGHT_EARLY, W_COPYRIGHT_LATE = 8, 6
W_NOTICE_EARLY,    W_NOTICE_LATE    = 5, 2
W_DATE_LINE = 4
W_FILENAME  = 4

_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")

_COPYRIGHT = re.compile(r"(?:©|\(c\)|\bcopyright\b)[^\n]{0,50}$", re.I)
_NOTICE = re.compile(
    r"(?:first\s+published|published|publication\s+date|\bedition|revised|updated|posted|"
    r"submitted|accepted|received:|date:|general\s+assembly|assembly|proceedings|conference|"
    r"symposium|workshop|congress|annual\s+meeting|arxiv|preprint)[^\n]{0,40}$",
    re.I,
)
# a year that follows these belongs to a reprint, not to the publication
_REPRINT = re.compile(r"(?:printing|impression|reprint(?:ed)?|reissue[d]?)[^\n]{0,15}$", re.I)
# a year followed by these is a third-party credit ("Copyright 1995, with permission from ...")
_CREDIT_AFTER = re.compile(r"^[^\n]{0,30}(?:with\s+permission|reprinted|reproduced|adapted\s+from)", re.I)
_AWARD_BEFORE = re.compile(r"(?:award|prize|medal|lecture|honou?r|fellow\w*)[^\n]{0,20}$", re.I)

_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
_DATE_LINE = re.compile(
    rf"(?:\d{{1,2}}\s+)?{_MONTH}\s+(?:\d{{1,2}},?\s+)?((?:19|20)\d{{2}})(?!\d)", re.I
)


@dataclass
class YearGuess:
    year: Optional[int]
    source: str = "not found"        # human-readable: where the year came from
    evidence: str = ""               # short quote that supports it
    confidence: str = "none"         # high | medium | low | none

    @property
    def label(self) -> str:
        return str(self.year) if self.year else "Undated"


def _snippet(text: str, start: int, end: int) -> str:
    a, b = max(0, start - 30), min(len(text), end + 30)
    return re.sub(r"\s+", " ", text[a:b]).strip()


def _filename_year(filename: str, max_year: int) -> Optional[int]:
    for m in re.finditer(r"(?<!\d)((?:19|20)\d{2})(?!\d)(?!\.\d{4})", filename or ""):
        y = int(m.group(1))
        if 1900 <= y <= max_year:
            return y
    return None


def _metadata_year(pdf_date: Optional[str], max_year: int) -> Optional[int]:
    m = re.search(r"((?:19|20)\d{2})", pdf_date or "")
    if m and 1900 <= int(m.group(1)) <= max_year:
        return int(m.group(1))
    return None


def detect_year(
    filename: str,
    pages: Dict[int, str],
    pdf_date: Optional[str] = None,
    now_year: Optional[int] = None,
) -> YearGuess:
    """
    filename : the uploaded file name
    pages    : {page_number: text} for the first pages of the document
    pdf_date : the PDF's own creation date string (e.g. "D:20210914165327+02'00'"), optional
    """
    max_year = (now_year or datetime.utcnow().year) + 1

    score: Dict[int, int] = {}
    best: Dict[int, Tuple[int, str, str]] = {}      # year -> (weight, source, evidence)

    def add(year: int, weight: int, source: str, evidence: str):
        if not (1900 <= year <= max_year):
            return
        score[year] = score.get(year, 0) + weight
        if year not in best or weight > best[year][0]:
            best[year] = (weight, source, evidence)

    seen_lines = set()
    weak: Dict[int, int] = {}

    for page_no in sorted(pages):
        if page_no > SCAN_PAGES:
            break
        text = pages[page_no] or ""
        early = page_no <= EARLY_PAGES

        for m in _YEAR.finditer(text):
            year = int(m.group(1))
            before = text[max(0, m.start() - 60):m.start()]
            after = text[m.end():m.end() + 50]
            key = (page_no, m.start() // 200, year)    # don't count one repeated line twice
            if key in seen_lines:
                continue

            if _REPRINT.search(before):
                continue                                # "8th printing 2008"
            if _CREDIT_AFTER.search(after):
                continue                                # "Copyright 1995, with permission from ..."

            if _COPYRIGHT.search(before):
                seen_lines.add(key)
                add(year, W_COPYRIGHT_EARLY if early else W_COPYRIGHT_LATE,
                    "copyright notice", _snippet(text, m.start(), m.end()))
            elif _NOTICE.search(before) and not _AWARD_BEFORE.search(before):
                seen_lines.add(key)
                add(year, W_NOTICE_EARLY if early else W_NOTICE_LATE,
                    "publication notice", _snippet(text, m.start(), m.end()))
            elif page_no <= WEAK_PAGES and not _AWARD_BEFORE.search(before) \
                    and not re.search(r"\bet\s+al\b|\[\d+\]", before + after[:12], re.I):
                if (page_no, year) not in seen_lines:
                    seen_lines.add((page_no, year))
                    weak[year] = weak.get(year, 0) + 1

        if early:
            for m in _DATE_LINE.finditer(text):
                add(int(m.group(1)), W_DATE_LINE, "date on the first pages",
                    re.sub(r"\s+", " ", m.group(0)).strip())

    fn_year = _filename_year(filename, max_year)
    if fn_year:
        add(fn_year, W_FILENAME, "file name", filename)

    if score:
        year = max(score, key=lambda y: (score[y], y))      # tie -> the later year (newer edition)
        weight, source, evidence = best[year]
        return YearGuess(year, source, evidence, "high" if weight >= W_NOTICE_EARLY else "medium")

    if weak:
        year = max(weak, key=lambda y: (weak[y], y))
        return YearGuess(year, "years mentioned on the first pages", str(year), "low")

    md_year = _metadata_year(pdf_date, max_year)
    if md_year:
        return YearGuess(md_year, "PDF file date (may be the scan date, not the publication year)",
                         pdf_date or "", "low")

    return YearGuess(None)
