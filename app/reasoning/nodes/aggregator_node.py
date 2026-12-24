import logging

from app.reasoning.state import QAState

logger = logging.getLogger(__name__)


def _printed_numbers(chunks) -> dict:
    """{doc_id: stored printed page numbers} for the documents these chunks come from."""
    doc_ids = {c.doc_id for c in chunks}
    if not doc_ids:
        return {}
    try:
        from app.storage.db import SessionLocal
        from app.storage import models
        db = SessionLocal()
        try:
            return dict(db.query(models.Document.doc_id, models.Document.page_numbers)
                        .filter(models.Document.doc_id.in_(doc_ids)).all())
        finally:
            db.close()
    except Exception as e:                       # a label only: never lose the evidence
        logger.warning(f"Printed page numbers unavailable: {e}")
        return {}


def page_label(page: int, stored_numbers) -> str:
    """'Page 21 (printed number 10)' when the page shows another number than its position."""
    from app.ingestion.page_numbers import printed_of
    printed = printed_of(stored_numbers, page)
    return f"Page {page}" + (f" (printed number {printed})" if printed is not None and printed != page else "")


def aggregator_node(state: QAState) -> QAState:
    """
    Node 3 — Formats retrieved chunks into a single evidence string
    that the LLM can read.

    Each chunk is labelled [1], [2], ... so the LLM can cite them
    in its answer and we can map citations back to real doc/page info.
    """
    chunks = state["retrieved_chunks"]
    numbers = _printed_numbers(chunks)

    evidence_parts = []
    for i, chunk in enumerate(chunks, start=1):
        evidence_parts.append(
            f"[{i}] {chunk.title}  |  {page_label(chunk.page_number, numbers.get(chunk.doc_id))}  |  {chunk.section}\n"
            f"{chunk.text}"
        )

    aggregated = "\n\n---\n\n".join(evidence_parts)

    return {**state, "aggregated_evidence": aggregated}
