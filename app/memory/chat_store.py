"""
Permanent chat history (SQLite), behind the sidebar's "Past chats".

Redis (session_manager) keeps the last few turns for one hour so follow-up questions
work. This store keeps every finished conversation until the user deletes it, so a chat
survives a page refresh or a restart and can be reopened and continued.
"""
import json
import logging
import re
import threading
from datetime import datetime
from typing import List, Optional

from sqlalchemy import func

from app.storage.db import SessionLocal
from app.storage import models

logger = logging.getLogger(__name__)

TITLE_MAX = 60
# Two requests in the same chat must not both take the same message positions.
_write_lock = threading.Lock()


def make_title(question: str) -> str:
    text = re.sub(r"\s+", " ", question or "").strip() or "Untitled chat"
    return text if len(text) <= TITLE_MAX else text[: TITLE_MAX - 1].rstrip() + "…"


def save_turn(project_id: str, session_id: str, question: str, answer: str,
              meta: Optional[dict] = None, scope: Optional[List[str]] = None) -> None:
    """Append one finished question + answer to the chat (creating the chat on its first turn)."""
    now = datetime.utcnow()
    stored_meta = dict(meta or {})
    if scope:
        stored_meta["scope"] = list(scope)
    with _write_lock:
        db = SessionLocal()
        try:
            chat = db.get(models.ChatSession, session_id)
            if chat is None:
                chat = models.ChatSession(session_id=session_id, project_id=project_id,
                                          title=make_title(question), created_at=now)
                db.add(chat)
            chat.updated_at = now
            last = (db.query(models.ChatMessage.position)
                    .filter_by(session_id=session_id)
                    .order_by(models.ChatMessage.position.desc()).first())
            pos = (last[0] + 1) if last else 0
            db.add(models.ChatMessage(session_id=session_id, position=pos, role="user",
                                      content=question, created_at=now))
            db.add(models.ChatMessage(session_id=session_id, position=pos + 1, role="assistant",
                                      content=answer, meta=json.dumps(stored_meta), created_at=now))
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()


def list_chats(project_id: str, limit: int = 50) -> List[dict]:
    db = SessionLocal()
    try:
        rows = (db.query(models.ChatSession)
                .filter_by(project_id=project_id)
                .order_by(models.ChatSession.updated_at.desc())
                .limit(limit).all())
        counts = dict(
            db.query(models.ChatMessage.session_id, func.count(models.ChatMessage.id))
            .filter(models.ChatMessage.session_id.in_([r.session_id for r in rows]),
                    models.ChatMessage.role == "user")
            .group_by(models.ChatMessage.session_id).all()
        ) if rows else {}
        return [{
            "session_id": r.session_id,
            "title":      r.title,
            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            "questions":  counts.get(r.session_id, 0),
        } for r in rows]
    finally:
        db.close()


def _message(m: "models.ChatMessage") -> dict:
    out = {"role": m.role, "content": m.content}
    if m.role == "assistant":
        try:
            meta = json.loads(m.meta or "{}")
        except ValueError:
            meta = {}
        scope = meta.pop("scope", None)
        out["meta"] = meta
        if scope:
            out["scope"] = scope
    return out


def get_chat(session_id: str) -> Optional[dict]:
    db = SessionLocal()
    try:
        chat = db.get(models.ChatSession, session_id)
        if chat is None:
            return None
        return {
            "session_id": chat.session_id,
            "project_id": chat.project_id,
            "title":      chat.title,
            "messages":   [_message(m) for m in chat.messages],
        }
    finally:
        db.close()


def recent_history(session_id: str, max_messages: int) -> List[dict]:
    """The chat's last messages as [{"role", "content"}] (for follow-ups after Redis expired)."""
    db = SessionLocal()
    try:
        rows = (db.query(models.ChatMessage)
                .filter_by(session_id=session_id)
                .order_by(models.ChatMessage.position.desc())
                .limit(max_messages).all())
        return [{"role": m.role, "content": m.content} for m in reversed(rows)]
    finally:
        db.close()


def delete_chat(session_id: str) -> bool:
    with _write_lock:
        db = SessionLocal()
        try:
            chat = db.get(models.ChatSession, session_id)
            if chat is None:
                return False
            db.delete(chat)
            db.commit()
            return True
        finally:
            db.close()
