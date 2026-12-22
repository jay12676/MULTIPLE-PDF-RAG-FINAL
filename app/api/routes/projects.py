"""The list of projects, for the sidebar's project dropdown."""
from fastapi import APIRouter
from sqlalchemy import case, func

from app.storage.db import SessionLocal
from app.storage import models

router = APIRouter()


@router.get("/projects")
def list_projects():
    """
    Every project that has documents or saved chats, most recently used first:
    [{"project_id", "documents", "indexed", "chats", "last_used"}].
    (A project only exists through what it holds; an empty one is not listed.)
    """
    db = SessionLocal()
    try:
        projects: dict = {}

        def entry(pid):
            return projects.setdefault(pid, {"project_id": pid, "documents": 0, "indexed": 0,
                                             "chats": 0, "last_used": None})

        def later(a, b):
            return b if a is None or (b is not None and b > a) else a

        doc_rows = (
            db.query(
                models.Document.project_id,
                func.count(models.Document.doc_id),
                func.sum(case((models.Document.status == "indexed", 1), else_=0)),
                func.max(models.Document.upload_date),
            )
            .group_by(models.Document.project_id)
            .all()
        )
        for pid, n, indexed, last in doc_rows:
            e = entry(pid)
            e["documents"], e["indexed"] = int(n or 0), int(indexed or 0)
            e["last_used"] = later(e["last_used"], last)

        chat_rows = (
            db.query(models.ChatSession.project_id, func.count(models.ChatSession.session_id),
                     func.max(models.ChatSession.updated_at))
            .group_by(models.ChatSession.project_id)
            .all()
        )
        for pid, n, last in chat_rows:
            e = entry(pid)
            e["chats"] = int(n or 0)
            e["last_used"] = later(e["last_used"], last)

        ordered = sorted(projects.values(),
                         key=lambda p: p["last_used"].isoformat() if p["last_used"] else "",
                         reverse=True)
        for p in ordered:
            p["last_used"] = p["last_used"].isoformat() if p["last_used"] else None
        return ordered
    finally:
        db.close()
