import re
import uuid
from dataclasses import dataclass
from typing import List, Optional, Tuple

from app.ingestion.pdf_parser import ParsedPage
from app.config import settings


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page_number: int
    level: int       # 1=doc summary  2=section  3=paragraph  4=sentence
    section: str
    text: str
    word_count: int
    bbox: Optional[str] = None   # "x0,y0,x1,y1" of a table / figure on its page


# Common academic / professional section headings
_SECTION_PATTERN = re.compile(
    r"^(abstract|introduction|background|related work|literature review|"
    r"methods?|methodology|materials?|experimental|experiments?|"
    r"results?|findings?|evaluation|discussion|conclusion|"
    r"summary|overview|references?|bibliography|appendix|"
    r"acknowledgements?|contributions?)[\s:\.\-]*$",
    re.IGNORECASE,
)


# A numbered heading on a line of its own: "15. SQL Injection Feature Engineering",
# "3.2.1 Interventions as Variables", "Chapter 4 Results"
_NUMBERED_HEADING = re.compile(
    r"^(?:(?:chapter|section|part)\s+)?(\d{1,2}(?:\.\d{1,2}){0,3})(\.?)\s+(\S.{2,90})$", re.IGNORECASE)
# A heading stops applying after this many pages without being seen again (books repeat
# their section title at the top of the pages; a missed next heading must not spread far)
MAX_HEADING_PAGES = 4
_SMALL_WORDS = {"a", "an", "the", "and", "or", "of", "for", "to", "in", "on", "at", "by", "with",
                "as", "from", "vs", "via", "into", "is", "are"}
_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"}
# Labels that are not headings (or say nothing about the content) are never added to search text
_NO_CONTEXT = {"", "main", "full_document", "table", "figure", "references", "reference",
               "bibliography", "acknowledgements", "acknowledgement"}


def heading_of(line: str) -> Optional[str]:
    """
    The heading a line states, or None. Known section names ("Introduction", "Methods")
    and numbered headings written in title case ("15. SQL Injection Feature Engineering").
    A numbered list item ("1. Collect the logs first."), a date ("8 June 2026 to ...") or an
    address ("32 Avenue of the Americas, New York, NY 10013") is not a heading.
    """
    line = line.strip()
    if _SECTION_PATTERN.match(line):
        return line.rstrip(":.- ").strip().capitalize()
    m = _NUMBERED_HEADING.match(line)
    if not m:
        return None
    number, dot, title = m.group(1), m.group(2), m.group(3).strip()
    words = title.split()
    if (len(words) > 12 or title[-1] in ".,;:" or not title[0].isupper()
            or words[0].lower().strip(",") in _MONTHS or re.search(r"\d{4}", title)
            or "@" in title or "http" in title.lower()
            or any(ord(ch) < 32 for ch in title)):          # formula symbols the PDF could not map
        return None
    # content words: not "of/the/and", at least 2 letters (not the X and Y of a formula)
    content = [w for w in words if w.lower() not in _SMALL_WORDS and len(re.sub(r"[^A-Za-z]", "", w)) >= 2]
    if not content:
        return None
    if sum(1 for w in content if w[0].isupper()) / len(content) < 0.75:
        return None                                   # a sentence or a formula, not a title
    if "." not in number and not dot and (len(content) < 2 or ":" in title):
        return None                                   # "12 Here ..." is a footnote
    return title


def search_text(text: str, section: Optional[str]) -> str:
    """
    What search reads for a chunk: its heading, then its text. A chunk that continues a
    section on the next page ("- special_character_ratio - encoding_ratio ...") never says
    what it is about; its heading ("SQL Injection Feature Engineering") does. The stored
    text, citations and answers are unchanged; only search (vectors, keywords, re-ranker)
    sees the heading.
    """
    heading = (section or "").strip()
    if (heading.lower() in _NO_CONTEXT or _SECTION_PATTERN.match(heading)
            or _SECTION_PATTERN.match(heading.rstrip("sS"))          # "Conclusions"
            or heading.lower() in text[:400].lower()):
        # generic names ("Introduction", "Results") say little and, in a paper whose other
        # headings are not found, would cover most of it; they still end the previous heading
        return text
    return f"{heading}\n{text}"


class Chunker:
    """
    Breaks a list of ParsedPage objects into 4 levels of chunks.

    Level 1 — 1 chunk per document (first 500 words, used for doc-level Q&A)
    Level 2 — 1 chunk per detected section (Introduction, Methods, etc.)
    Level 3 — sliding-window paragraph chunks  ← main retrieval unit
    Level 4 — individual sentence chunks (used for exact citation pinpointing)
    """

    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE,
        overlap: int = settings.CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size   # words per paragraph chunk
        self.overlap = overlap         # overlapping words between consecutive chunks

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_document(
        self, doc_id: str, pages: List[ParsedPage]
    ) -> List[Chunk]:
        """
        Main entry point.  Returns all chunks for a document across all 4 levels.
        """
        page_texts: List[Tuple[int, str]] = [
            (p.page_number, p.text)
            for p in pages
            if p.text.strip()
        ]

        if not page_texts:
            return []

        chunks: List[Chunk] = []

        # detect sections once, reused across levels 2–4
        sections = self._detect_sections(page_texts)

        chunks += self._level1_summary(doc_id, page_texts)
        chunks += self._level2_sections(doc_id, sections)
        chunks += self._level3_paragraphs(doc_id, page_texts, sections)
        # Level 4 (sentence chunks) skipped — too many chunks for large books,
        # level 3 paragraph chunks are sufficient for retrieval quality.
        chunks += self.visual_chunks(doc_id, [v for p in pages for v in getattr(p, "visuals", [])])

        return chunks

    MIN_VISUAL_WORDS = 4

    def visual_chunks(self, doc_id: str, visuals: list) -> List[Chunk]:
        """
        One level-3 chunk per table part / described figure (app/ingestion/visuals.py).
        Kept whole (a Markdown table must not be cut mid-row) and tagged with the region,
        so a citation can outline the table or figure on the page.
        """
        chunks = []
        for v in visuals:
            if v.kind == "figure" and not (v.text or v.caption):
                continue                      # not described (yet): nothing to search
            text = v.chunk_text()
            if len(text.split()) < self.MIN_VISUAL_WORDS:
                continue
            chunk = self._make_chunk(doc_id, v.page_number, 3, v.kind, text)
            chunk.bbox = v.bbox_str
            chunks.append(chunk)
        return chunks

    # ------------------------------------------------------------------
    # Level builders
    # ------------------------------------------------------------------

    def _level1_summary(
        self, doc_id: str, page_texts: List[Tuple[int, str]]
    ) -> List[Chunk]:
        full_text = " ".join(text for _, text in page_texts)
        # keep first 500 words as the document summary chunk
        summary = " ".join(full_text.split()[: 500])
        return [self._make_chunk(doc_id, 1, 1, "full_document", summary)]

    def _level2_sections(
        self,
        doc_id: str,
        sections: List[Tuple[str, str, int]],   # (name, text, page_num)
    ) -> List[Chunk]:
        chunks = []
        for name, text, page_num in sections:
            if len(text.split()) > 10:
                chunks.append(
                    self._make_chunk(doc_id, page_num, 2, name, text)
                )
        return chunks

    def _level3_paragraphs(
        self,
        doc_id: str,
        page_texts: List[Tuple[int, str]],
        sections: List[Tuple[str, str, int]],
    ) -> List[Chunk]:
        chunks = []
        windows = self.page_windows(page_texts)
        per_page: dict = {}
        for page_num, _, _ in windows:
            per_page[page_num] = per_page.get(page_num, 0) + 1
        for page_num, window, heading in windows:
            section = heading or self._section_for_page(page_num, sections)
            words = len(window.split())
            # A short page (a slide with a title and a few bullets) is still kept when it is the
            # page's only text, so "what is on slide 3?" has that slide to answer from.
            if words > 20 or (per_page[page_num] == 1 and words >= self.MIN_PAGE_WORDS):
                chunks.append(self._make_chunk(doc_id, page_num, 3, section, window))
        return chunks

    MIN_PAGE_WORDS = 4

    def page_windows(self, page_texts: List[Tuple[int, str]]) -> List[Tuple[int, str, Optional[str]]]:
        """
        Every paragraph window of every page with the heading it falls under:
        [(page, window text, heading or None)]. The heading is the last one seen
        before the window starts, so it carries over to the next pages until a new one.
        """
        out = []
        current: Optional[str] = None
        seen_on = 0                                        # page the current heading was last seen
        for page_num, page_text in page_texts:
            if current and page_num - seen_on > MAX_HEADING_PAGES:
                current = None
            changes = []                                   # (word offset, heading)
            offset = 0
            for line in page_text.split("\n"):
                found = heading_of(line)
                if found:
                    changes.append((offset, found))
                offset += len(line.split())
            for start, window in self._windows_with_start(page_text):
                for at, found in changes:
                    if at <= start:
                        current, seen_on = found, page_num
                out.append((page_num, window, current))
            if changes:
                current, seen_on = changes[-1][1], page_num
        return out

    def _windows_with_start(self, text: str) -> List[Tuple[int, str]]:
        """_sliding_window, with the word offset each window starts at."""
        windows = self._sliding_window(text)
        step = max(1, self.chunk_size - self.overlap)
        return [(i * step if len(windows) > 1 else 0, w) for i, w in enumerate(windows)]

    def _level4_sentences(
        self,
        doc_id: str,
        page_texts: List[Tuple[int, str]],
        sections: List[Tuple[str, str, int]],
    ) -> List[Chunk]:
        chunks = []
        for page_num, page_text in page_texts:
            section = self._section_for_page(page_num, sections)
            for sent in self._split_sentences(page_text):
                # skip very short / noisy sentences
                if len(sent.split()) >= 8:
                    chunks.append(
                        self._make_chunk(doc_id, page_num, 4, section, sent)
                    )
        return chunks

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_chunk(
        self,
        doc_id: str,
        page_number: int,
        level: int,
        section: str,
        text: str,
    ) -> Chunk:
        return Chunk(
            chunk_id=str(uuid.uuid4()),
            doc_id=doc_id,
            page_number=page_number,
            level=level,
            section=section,
            text=text.strip(),
            word_count=len(text.split()),
        )

    def _sliding_window(self, text: str) -> List[str]:
        """Split text into overlapping word windows of size chunk_size."""
        words = text.split()
        if len(words) <= self.chunk_size:
            return [text]

        windows = []
        start = 0
        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            windows.append(" ".join(words[start:end]))
            if end == len(words):
                break
            start += self.chunk_size - self.overlap
        return windows

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences on . ! ? boundaries."""
        raw = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in raw if s.strip()]

    def _detect_sections(
        self, page_texts: List[Tuple[int, str]]
    ) -> List[Tuple[str, str, int]]:
        """
        Scan every line across all pages.
        When a line matches a known section heading, start a new section.
        Returns list of (section_name, section_text, start_page).
        """
        sections: List[Tuple[str, str, int]] = []
        current_name = "main"
        current_lines: List[str] = []
        current_page = page_texts[0][0]

        for page_num, page_text in page_texts:
            for line in page_text.split("\n"):
                stripped = line.strip()
                if _SECTION_PATTERN.match(stripped):
                    # save the section we just finished
                    if current_lines:
                        sections.append(
                            (current_name, " ".join(current_lines), current_page)
                        )
                    current_name = stripped.lower().rstrip(":.-")
                    current_lines = []
                    current_page = page_num
                else:
                    if stripped:
                        current_lines.append(stripped)

        # save the final section
        if current_lines:
            sections.append(
                (current_name, " ".join(current_lines), current_page)
            )

        return sections

    def _section_for_page(
        self, page_num: int, sections: List[Tuple[str, str, int]]
    ) -> str:
        """
        The known section ("introduction", "references", ...) active on the given page, or
        "main". Like a heading, it stops applying MAX_HEADING_PAGES pages after it started:
        a book's table of contents lists "Bibliography", and without the limit every later
        page was labelled "bibliography" (Pearl: pages 17-65, Chapter 1 included).
        """
        result, started = "main", None
        for name, _, section_page in sections:
            if section_page <= page_num:
                result, started = name, section_page
        if started is not None and page_num - started > MAX_HEADING_PAGES:
            return "main"
        return result
