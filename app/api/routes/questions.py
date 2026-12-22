"""
POST /questions/run?project_id=...  — run pipeline and return results immediately (synchronous)
GET  /questions?project_id=...      — return cached smart questions
"""
import logging
from datetime import datetime
from typing import Annotated, List, Optional

from fastapi import APIRouter, HTTPException, Query
from app.storage.db import SessionLocal
from app.storage import models
from app.reasoning.questions_graph import questions_chain
from app.reasoning.ai_errors import ai_failure_message

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/questions/run", tags=["Smart Questions"])
def run_questions(project_id: str, topic: str = "", doc_ids: Annotated[Optional[List[str]], Query()] = None):
    """
    Run question generation synchronously and return results immediately.
    With doc_ids: questions about those documents only, returned without being saved.
    """
    chosen = [d for d in (doc_ids or []) if d]
    try:
        state = questions_chain.invoke({
            "project_id": project_id,
            "doc_ids":    chosen,
            "topic":      topic,
            "context":    "",
            "questions":  [],
        })
    except Exception as e:
        logger.error(f"Questions pipeline error: {e}")
        raise HTTPException(503 if ai_failure_message(e) else 500,
                            ai_failure_message(e) or "Something went wrong while generating questions. Please try again.")
    if chosen:
        items = [{"id": f"chosen-{i}", "question": q.get("question", ""),
                  "category": q.get("category", "factual")}
                 for i, q in enumerate(state.get("questions") or []) if q.get("question")]
        return sorted(items, key=lambda q: q["category"])
    return get_questions(project_id)


@router.get("/questions", tags=["Smart Questions"])
def get_questions(project_id: str):
    """Return all stored smart questions for a project."""
    db = SessionLocal()
    try:
        rows = (
            db.query(models.SmartQuestion)
            .filter_by(project_id=project_id)
            .order_by(models.SmartQuestion.category, models.SmartQuestion.created_at)
            .all()
        )
        return [
            {
                "id":       r.id,
                "question": r.question,
                "category": r.category,
            }
            for r in rows
        ]
    finally:
        db.close()
