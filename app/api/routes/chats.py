"""Past chats: list, open and delete saved conversations (see app/memory/chat_store.py)."""
from fastapi import APIRouter, HTTPException

from app.memory import chat_store
from app.memory.session_manager import session_manager

router = APIRouter()


@router.get("/chats")
def list_chats(project_id: str, limit: int = 50):
    """The project's chats, most recently used first."""
    return chat_store.list_chats(project_id, limit=max(1, min(limit, 200)))


@router.get("/chats/{session_id}")
def get_chat(session_id: str):
    """One chat with all its messages (answers include their sources and confidence)."""
    chat = chat_store.get_chat(session_id)
    if chat is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat


@router.delete("/chats/{session_id}")
def delete_chat(session_id: str):
    if not chat_store.delete_chat(session_id):
        raise HTTPException(status_code=404, detail="Chat not found")
    session_manager.clear(session_id)          # forget its follow-up memory too
    return {"status": "deleted", "session_id": session_id}
