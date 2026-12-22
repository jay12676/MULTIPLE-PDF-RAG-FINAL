"""
POST /contradictions/run?project_id=...  — run pipeline and return results immediately (synchronous)
GET  /contradictions?project_id=...      — return cached contradictions
"""
import logging

from typing import Annotated, List, Optional

from fastapi import APIRouter, Query
from app.storage.db import SessionLocal
from app.storage import models
from app.retrieval.scope import with_copies
from app.reasoning.contradiction_graph import contradiction_chain

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/contradictions/run", tags=["Contradictions"])
def run_contradictions(project_id: str):
    """Run contradiction detection synchronously and return results immediately."""
    try:
        contradiction_chain.invoke({
            "project_id":     project_id,
            "doc_chunks":     {},
            "contradictions": [],
            "scan":           {},
        })
    except Exception as e:
        logger.error(f"Contradiction pipeline error: {e}")
    return get_contradictions(project_id, None)


@router.get("/contradictions", tags=["Contradictions"])
def get_contradictions(project_id: str, doc_ids: Annotated[Optional[List[str]], Query()] = None):
    """
    Return the stored contradictions for a project. With doc_ids, only those between two
    of the chosen documents (the scan itself always compares every pair of documents).
    """
    db = SessionLocal()
    try:
        chosen = with_copies(db, project_id, doc_ids) if doc_ids else None
        rows = (
            db.query(models.Contradiction)
            .filter_by(project_id=project_id)
            .order_by(models.Contradiction.confidence.desc())
            .all()
        )
        result = []
        stale = []
        for r in rows:
            doc1 = db.query(models.Document).filter_by(doc_id=r.doc_id_1).first()
            doc2 = db.query(models.Document).filter_by(doc_id=r.doc_id_2).first()
            if doc1 is None or doc2 is None:
                # A document was deleted after this was found (older versions left these behind).
                stale.append(r)
                continue
            if chosen is not None and not (r.doc_id_1 in chosen and r.doc_id_2 in chosen):
                continue
            result.append({
                "id":          r.id,
                "topic":       r.topic,
                "doc_a":       doc1.filename,
                "doc_id_a":    r.doc_id_1,
                "text_a":      r.text_1,
                "doc_b":       doc2.filename,
                "doc_id_b":    r.doc_id_2,
                "text_b":      r.text_2,
                "explanation": r.explanation,
                "confidence":  r.confidence,
                "created_at":  r.created_at.isoformat(),
            })
        if stale:
            for r in stale:
                db.delete(r)
            db.commit()
        return result
    finally:
        db.close()


@router.get("/contradictions/status", tags=["Contradictions"])
def get_contradiction_status(project_id: str):
    """
    What the last scan managed to do, so "nothing found" can be told apart from "could not check".

      scanned        false if this project has never been scanned
      complete       true when every planned comparison ran
      checks_total   comparisons the scan set out to make
      checks_failed  ...that could not run (AI service busy, errors)
      reason         rate_limit_daily | rate_limit | error | "" (complete)
    """
    db = SessionLocal()
    try:
        row = db.query(models.ContradictionScan).filter_by(project_id=project_id).first()
        if row is None:
            return {"scanned": False, "complete": True, "checks_total": 0, "checks_failed": 0,
                    "reason": "", "found": 0, "scanned_at": None}
        return {
            "scanned":       True,
            "complete":      (row.checks_failed or 0) == 0,
            "checks_total":  row.checks_total or 0,
            "checks_failed": row.checks_failed or 0,
            "reason":        row.reason or "",
            "found":         row.found or 0,
            "scanned_at":    row.scanned_at.isoformat() if row.scanned_at else None,
        }
    finally:
        db.close()
