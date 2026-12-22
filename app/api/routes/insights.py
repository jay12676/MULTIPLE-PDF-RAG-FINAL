"""
POST /insights/run?project_id=...  — run pipeline and return results immediately (synchronous)
GET  /insights?project_id=...      — return cached proactive insights
"""
import logging
from datetime import datetime
from typing import Annotated, List, Optional

from fastapi import APIRouter, HTTPException, Query
from app.storage.db import SessionLocal
from app.storage import models
from app.reasoning.insights_graph import insights_chain
from app.reasoning.ai_errors import ai_failure_message

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/insights/run", tags=["Insights"])
def run_insights(project_id: str, topic: str = "", doc_ids: Annotated[Optional[List[str]], Query()] = None):
    """
    Run insight mining synchronously and return results immediately.
    With doc_ids: insights from those documents only, returned without being saved.
    """
    chosen = [d for d in (doc_ids or []) if d]
    try:
        state = insights_chain.invoke({
            "project_id": project_id,
            "doc_ids":    chosen,
            "topic":      topic,
            "evidence":   "",
            "doc_map":    {},
            "insights":   [],
        })
    except Exception as e:
        logger.error(f"Insights pipeline error: {e}")
        raise HTTPException(503 if ai_failure_message(e) else 500,
                            ai_failure_message(e) or "Something went wrong while mining insights. Please try again.")
    if chosen:
        now = datetime.utcnow().isoformat()
        known = set((state.get("doc_map") or {}).values())
        items = [{
            "id":              f"chosen-{i}",
            "insight_type":    it.get("insight_type", "pattern"),
            "title":           it.get("title", ""),
            "description":     it.get("description", ""),
            "supporting_docs": [f for f in it.get("supporting_docs", []) if f in known],
            "created_at":      now,
        } for i, it in enumerate(state.get("insights") or [])]
        return sorted(items, key=lambda x: x["insight_type"])
    return get_insights(project_id)


@router.get("/insights", tags=["Insights"])
def get_insights(project_id: str):
    """Return all stored insights for a project."""
    db = SessionLocal()
    try:
        rows = (
            db.query(models.Insight)
            .filter_by(project_id=project_id)
            .order_by(models.Insight.insight_type, models.Insight.created_at.desc())
            .all()
        )
        result = []
        for r in rows:
            supporting_filenames = []
            if r.supporting_docs:
                for doc_id in r.supporting_docs.split(","):
                    doc = db.query(models.Document).filter_by(doc_id=doc_id.strip()).first()
                    if doc:
                        supporting_filenames.append(doc.filename)
            result.append({
                "id":              r.id,
                "insight_type":    r.insight_type,
                "title":           r.title,
                "description":     r.description,
                "supporting_docs": supporting_filenames,
                "created_at":      r.created_at.isoformat(),
            })
        return result
    finally:
        db.close()
