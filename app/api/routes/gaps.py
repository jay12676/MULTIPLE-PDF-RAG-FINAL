"""
POST /gaps/run?project_id=...   — run pipeline and return results immediately (synchronous)
GET  /gaps?project_id=...       — return cached knowledge gaps
"""
import logging
from datetime import datetime
from typing import Annotated, List, Optional

from fastapi import APIRouter, HTTPException, Query
from app.storage.db import SessionLocal
from app.storage import models
from app.reasoning.gap_graph import gap_chain
from app.reasoning.ai_errors import ai_failure_message

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/gaps/run", tags=["Knowledge Gaps"])
def run_gaps(project_id: str, doc_ids: Annotated[Optional[List[str]], Query()] = None):
    """
    Run the gap pipeline synchronously and return results immediately.
    With doc_ids: only those documents are analysed, and the result is returned without
    replacing the project's saved gaps (those always cover every document).
    """
    chosen = [d for d in (doc_ids or []) if d]
    try:
        state = gap_chain.invoke({
            "project_id":    project_id,
            "doc_ids":       chosen,
            "doc_summaries": [],
            "gaps":          [],
        })
    except Exception as e:
        logger.error(f"Gap pipeline error: {e}")
        raise HTTPException(503 if ai_failure_message(e) else 500,
                            ai_failure_message(e) or "Something went wrong while looking for gaps. Please try again.")
    if chosen:
        now = datetime.utcnow().isoformat()
        return [{"id": f"chosen-{i}", "topic": g.get("topic", "Unknown"),
                 "description": g.get("description", ""), "created_at": now}
                for i, g in enumerate(state.get("gaps") or [])]
    # Return fresh results after pipeline completes
    return get_gaps(project_id)


@router.get("/gaps", tags=["Knowledge Gaps"])
def get_gaps(project_id: str):
    """Return all stored knowledge gaps for a project."""
    db = SessionLocal()
    try:
        rows = (
            db.query(models.KnowledgeGap)
            .filter_by(project_id=project_id)
            .order_by(models.KnowledgeGap.created_at.desc())
            .all()
        )
        return [
            {
                "id":          r.id,
                "topic":       r.topic,
                "description": r.description,
                "created_at":  r.created_at.isoformat(),
            }
            for r in rows
        ]
    finally:
        db.close()
