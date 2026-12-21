"""
Detects chunks that match a query but carry no real content:
bibliography / reference lists and table-of-contents pages.

Used by retrieval (so they don't waste evidence slots or produce junk citations)
and by the contradiction detector (so it never compares a reference list).
"""
import re

_YEAR = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b")
_BIB_MARKERS = re.compile(
    r"\b(?:Proceedings|Journal|Conference|Technical Report|Press|Springer|arXiv|"
    r"pp\.|pages \d+|Vol\.|Transactions|Workshop|Symposium)\b",
    re.IGNORECASE,
)
# "1.1.2 Basic Concepts ...", "6.3 Graphs ..." — numbered headings as in a table of contents
_TOC_ENTRY = re.compile(r"\b\d{1,2}(?:\.\d{1,2}){1,3}\s+[A-Z][a-z]")
_DOT_LEADER = re.compile(r"\.{4,}")
_REF_HEADING = re.compile(r"^\s*(?:references|bibliography)\b", re.IGNORECASE)


def is_low_value_text(text: str, section: str = "") -> bool:
    """
    True for reference lists and table-of-contents style text.

    `section` is accepted for call-site convenience but deliberately NOT used:
    the chunker's section label is "sticky" (a "References" heading keeps applying
    to every following page), so it wrongly marks real content. Only the text decides.
    """
    # A page that opens with a "References" / "Bibliography" heading is a reference list
    if _REF_HEADING.match(text):
        return True

    words = text.split()
    if len(words) < 15:
        return False

    # Table of contents: many numbered headings, or dotted leaders
    if len(_TOC_ENTRY.findall(text)) >= 6 or len(_DOT_LEADER.findall(text)) >= 3:
        return True

    # Bibliography: dense in years AND publication vocabulary
    years = len(_YEAR.findall(text))
    markers = len(_BIB_MARKERS.findall(text))
    if years >= 6 and years / len(words) > 0.03 and markers >= 3:
        return True

    return False
