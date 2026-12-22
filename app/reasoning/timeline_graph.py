"""
Task 17 — Document Evolution Timeline
========================================
Builds a chronological timeline of how findings / methodologies evolved across
the uploaded documents.  Run on-demand when the user opens the Timeline tab.

Flow:
  extract_dates_and_claims → order_timeline → format_timeline → END

The YEAR of each document is worked out deterministically from the document itself
(copyright / publication notices, dated first-page lines, the file name) by
app/reasoning/doc_year.py. The LLM is only asked for the key claims. A document with
no date evidence is shown as "Undated" — never given its upload year.

Output: list of timeline events, each with a year (and where it came from), document, and claim.
Results are returned (not persisted) since they are expensive to regenerate
and displayed immediately.
"""
import json
import logging
import re
from typing import TypedDict, List, Optional

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

from app.config import settings
from app.reasoning.ai_errors import raise_if_ai_down
from app.reasoning.doc_sampling import sample_passages
from app.reasoning.doc_year import detect_year
from app.storage.db import SessionLocal
from app.storage import models
from app.retrieval.scope import scoped_documents

logger = logging.getLogger(__name__)

_llm = ChatGroq(
    model=settings.GROQ_MODEL,
    api_key=settings.GROQ_API_KEY,
    temperature=0.2,
    max_tokens=1500,
)


# ── State ────────────────────────────────────────────────────────────────────

class TimelineState(TypedDict):
    project_id:      str
    doc_ids:         List[str]    # chosen documents (empty = all)
    doc_texts:       List[dict]   # [{"filename", "year", "year_source", "year_evidence", "year_confidence", "passages"}]
    raw_events:      List[dict]   # extracted but unsorted
    timeline:        List[dict]   # final sorted timeline


# ── Nodes ────────────────────────────────────────────────────────────────────

YEAR_SCAN_PAGES = 10          # the title / copyright pages are all at the front


def _pdf_creation_date(file_path: Optional[str]) -> Optional[str]:
    """The PDF's own creation date (often the scan date, so only a last-resort hint)."""
    if not file_path:
        return None
    try:
        import fitz
        with fitz.open(file_path) as pdf:
            return (pdf.metadata or {}).get("creationDate")
    except Exception:
        return None


def _guess_year(db, doc):
    """Collect the document's first pages from its stored chunks and detect the year."""
    rows = (
        db.query(models.Chunk.page_number, models.Chunk.text)
        .filter(models.Chunk.doc_id == doc.doc_id,
                models.Chunk.level == 3,
                models.Chunk.page_number <= YEAR_SCAN_PAGES)
        .order_by(models.Chunk.page_number)
        .all()
    )
    pages: dict = {}
    for page_number, text in rows:
        pages[page_number] = (pages.get(page_number, "") + "\n" + (text or "")).strip()
    return detect_year(doc.filename, pages, _pdf_creation_date(doc.file_path))


def extract_dates_and_claims(state: TimelineState) -> TimelineState:
    """
    For each document: work out its year (from the document itself) and pick
    passages spread evenly across the WHOLE document for the LLM to draw claims from.
    """
    db = SessionLocal()
    try:
        docs = scoped_documents(db, state["project_id"], state.get("doc_ids"))
        doc_texts: List[dict] = []
        for doc in docs:
            rows = (
                db.query(models.Chunk.page_number, models.Chunk.text)
                .filter_by(doc_id=doc.doc_id, level=3)
                .order_by(models.Chunk.page_number)
                .all()
            )
            passages = sample_passages([(p, t) for p, t in rows])
            guess = _guess_year(db, doc)
            doc_texts.append({
                "filename":        doc.filename,
                "year":            guess.label,                 # "2009" or "Undated"
                "year_source":     guess.source,
                "year_evidence":   guess.evidence,
                "year_confidence": guess.confidence,
                "passages":        passages,                    # [(page, text)] from across the document
            })
        return {**state, "doc_texts": doc_texts}
    finally:
        db.close()


def order_timeline(state: TimelineState) -> TimelineState:
    """Ask the LLM to extract timeline events from each document."""
    raw_events: List[dict] = []

    for doc in state["doc_texts"]:
        passages = doc["passages"]
        shown_pages = {page for page, _ in passages}
        body = "\n\n".join(f"[p. {page}] {text}" for page, text in passages)
        prompt = f"""Extract timeline information from this document.

Filename: {doc['filename']}
Publication year: {doc['year']}  (already determined from the document; do not change or guess it)

These passages are spread from the start to the end of the document, so the findings you
choose should cover different parts of it, not just the opening:

{body}

Extract 3-4 key findings, claims, or methodological advances that these passages support.
Each must be stated in the passage it cites. Skip praise, history of the field and
anything the passages do not actually say.

Return a JSON object:
{{
  "filename": "{doc['filename']}",
  "events": [
    {{"claim": "<one concise key finding or claim>", "page": <page number of the passage it comes from>, "importance": "high|medium|low"}}
  ]
}}

Respond with only the JSON object, no markdown."""

        events: list = []
        if not passages:
            logger.info(f"No usable body text to sample for {doc['filename']}")
        else:
            try:
                resp = _llm.invoke([
                    SystemMessage(content="You are a timeline extractor. Return only valid JSON."),
                    HumanMessage(content=prompt),
                ])
                raw = resp.content.strip()
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                event = json.loads(raw)
                events = event.get("events", []) if isinstance(event, dict) else []
            except Exception as e:
                raise_if_ai_down(e)   # tell the user, and keep the saved results
                logger.warning(f"Timeline extraction failed for {doc['filename']}: {e}")
                events = []

        # A cited page must be one the model was actually shown; otherwise drop it.
        for ev in events:
            if not isinstance(ev, dict):
                continue
            page = ev.get("page")
            ev["page"] = page if isinstance(page, int) and page in shown_pages else None
        events = [ev for ev in events if isinstance(ev, dict)]
        # The year always comes from the document itself, never from the model
        raw_events.append({
            "year":            doc["year"],
            "year_source":     doc["year_source"],
            "year_evidence":   doc["year_evidence"],
            "year_confidence": doc["year_confidence"],
            "filename":        doc["filename"],
            "events":          events,
        })

    return {**state, "raw_events": raw_events}


def format_timeline(state: TimelineState) -> TimelineState:
    """Sort events chronologically, deduplicate, and flatten into a list of timeline items."""
    def _sort_key(e):
        # undated documents go last
        m = re.match(r"(\d{4})", str(e.get("year", "")))
        return int(m.group(1)) if m else 9999

    sorted_events = sorted(state["raw_events"], key=_sort_key)

    timeline: List[dict] = []
    seen_claims: set = set()          # deduplicate identical claims

    for doc_event in sorted_events:
        year     = doc_event.get("year", "Undated")
        filename = doc_event.get("filename", "")
        for ev in doc_event.get("events", []):
            claim = ev.get("claim", "").strip()
            if not claim:
                continue
            # Skip exact duplicates (same claim text already seen)
            claim_key = claim.lower()[:80]
            if claim_key in seen_claims:
                continue
            seen_claims.add(claim_key)
            timeline.append({
                "year":            year,
                "year_source":     doc_event.get("year_source", ""),
                "year_evidence":   doc_event.get("year_evidence", ""),
                "year_confidence": doc_event.get("year_confidence", "none"),
                "filename":        filename,
                "claim":           claim,
                "page":            ev.get("page"),
                "importance":      ev.get("importance", "medium"),
            })

    return {**state, "timeline": timeline}


# ── Graph ────────────────────────────────────────────────────────────────────

def build_timeline_graph():
    g = StateGraph(TimelineState)
    g.add_node("extract_dates_and_claims", extract_dates_and_claims)
    g.add_node("order_timeline",           order_timeline)
    g.add_node("format_timeline",          format_timeline)

    g.set_entry_point("extract_dates_and_claims")
    g.add_edge("extract_dates_and_claims", "order_timeline")
    g.add_edge("order_timeline",           "format_timeline")
    g.add_edge("format_timeline",          END)
    return g.compile()


timeline_chain = build_timeline_graph()
