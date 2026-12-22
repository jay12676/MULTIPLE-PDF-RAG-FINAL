import json
import logging
import re
from typing import List, Optional

import groq
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, field_validator

from app.config import settings
from app.memory import chat_store
from app.memory.session_manager import MAX_MESSAGES, session_manager
from app.reasoning.nodes.formatter_node import formatter_node
from app.reasoning.nodes.reasoning_node import stream_answer
from app.reasoning.qa_graph import prepare_chain, qa_chain
from app.storage.db import SessionLocal
from app.storage import models
from app.storage.project_names import check_project_id

router = APIRouter()
logger = logging.getLogger(__name__)


# ── Request schema ──────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question:   str
    project_id: str
    session_id: str  = "default"
    top_k:      int  = 20
    stream:     bool = True
    # Ask only about these documents (their doc_ids). None or empty = every document.
    doc_ids:    Optional[List[str]] = None

    @field_validator("project_id")
    @classmethod
    def _safe_project_id(cls, value: str) -> str:
        return check_project_id(value)       # a name like "../x" is refused (422)


# ── Endpoint ────────────────────────────────────────────────────────────────

@router.post("/query")
def query(req: QueryRequest):
    """
    Run the full RAG pipeline for a user question and stream the answer.

    Streaming format (Server-Sent Events), sent live while the pipeline runs:
      data: {"type": "status",   "stage": "searching" | "reasoning" | "sources"}
      data: {"type": "token",    "content": "..."}     <- as the model writes it
      data: {"type": "metadata", "citations": [...], "confidence": 0.87, ...}
      data: [DONE]

    NOTE: this is a plain `def` on purpose. The pipeline (retrieval, reranking, several
    blocking LLM calls) takes seconds; as `async def` it would freeze the whole event
    loop and stall every other request. FastAPI runs a plain `def` in a worker thread.

    Streamlit reads this with:
      response = requests.post(..., stream=True)
      for line in response.iter_lines(): ...
    """
    # 1. Load conversation history: Redis keeps the last turns for an hour; a reopened
    #    older chat (or one continued after a restart) falls back to the saved copy.
    history = session_manager.get_history(req.session_id)
    try:
        saved = chat_store.recent_history(req.session_id, MAX_MESSAGES)
        if len(saved) > len(history):
            history = saved
    except Exception as e:
        logger.warning(f"Could not read saved chat history: {e}")

    # 2. Build initial LangGraph state
    initial_state = {
        "user_query":           req.question,
        "project_id":           req.project_id,
        "session_id":           req.session_id,
        "conversation_history": history,
        "doc_ids":              [d for d in (req.doc_ids or []) if d],
        "scope_names":          [],
        "scope_groups":         [],
        "standalone_query":     req.question,
        "sub_questions":        [],
        "retrieved_chunks":     [],
        "aggregated_evidence":  "",
        "iterations":           0,
        "final_answer":         "",
        "citations":            [],
        "confidence":           0.0,
        "confidence_detail":    {},
        "follow_up_questions":  [],
    }

    # 3a. Streaming: the pipeline runs INSIDE the response generator so the
    #     browser receives words while the model is still writing them.
    if req.stream:
        return StreamingResponse(
            _stream_live(req, initial_state),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # 3b. Non-streaming JSON: run LangGraph (decompose > retrieve > aggregate > reason > format)
    try:
        result = qa_chain.invoke(initial_state)
    except Exception as e:
        logger.error(f"Query pipeline failed: {e}", exc_info=True)
        return {"answer": _error_message(e), "citations": [], "confidence": 0.0, "follow_up_questions": []}

    # 4. Save turn to session memory, the chat history, then the audit log
    session_manager.add_turn(req.session_id, req.question, result["final_answer"])
    _save_chat(req, result)
    _save_audit(req, result)

    return {
        "answer":              result["final_answer"],
        "citations":           result["citations"],
        "confidence":          result["confidence"],
        "confidence_detail":   result.get("confidence_detail", {}),
        "follow_up_questions": result["follow_up_questions"],
    }


# ── Streaming generator ─────────────────────────────────────────────────────

def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _stream_live(req: QueryRequest, state: dict):
    """
    Runs the whole pipeline and yields Server-Sent Events as it goes.

    A plain (sync) generator on purpose: Starlette iterates it in a worker
    thread, so the blocking retrieval / LLM calls never freeze the event loop.

    Order of events: status(searching) -> status(reasoning) -> token... ->
    status(sources) -> metadata -> [DONE]. If anything fails mid-way the error
    is sent as a final token (the response has already started, so it cannot be
    an HTTP error) and nothing is saved to memory or the audit log.
    """
    parts: list = []
    try:
        yield _sse({"type": "status", "stage": "searching"})
        state = prepare_chain.invoke(state)

        yield _sse({"type": "status", "stage": "reasoning"})
        for kind, text in stream_answer(state):
            if kind == "token":
                parts.append(text)
                yield _sse({"type": "token", "content": text})

        answer = "".join(parts)
        if not answer.strip():
            raise RuntimeError("The model returned an empty answer.")

        # Citations, exact quotes and follow-ups need the finished answer.
        yield _sse({"type": "status", "stage": "sources"})
        state = formatter_node({**state, "final_answer": answer})
        answer = state.get("final_answer") or answer        # citations normalised to [n]

        yield _sse({
            "type":                "metadata",
            "citations":           state.get("citations", []),
            "confidence":          state.get("confidence", 0.0),
            "confidence_detail":   state.get("confidence_detail", {}),
            "follow_up_questions": state.get("follow_up_questions", []),
        })
        yield "data: [DONE]\n\n"
    except Exception as e:
        logger.error(f"Streaming query failed: {e}", exc_info=True)
        # Tell the UI to discard what it showed so far: a partial answer must not
        # look like a finished one.
        yield _sse({"type": "token", "content": _error_message(e), "replace": bool(parts)})
        yield _sse({"type": "metadata", "citations": [], "confidence": 0.0, "follow_up_questions": []})
        yield "data: [DONE]\n\n"
        return

    # Only a fully finished answer is remembered and audited.
    state["final_answer"] = answer
    session_manager.add_turn(req.session_id, req.question, answer)
    _save_chat(req, state)
    _save_audit(req, state)


# ── Error helpers ───────────────────────────────────────────────────────────

def _rate_limit_message(error_str: str) -> str:
    """Build a human-readable rate-limit message, including retry time if available."""
    retry_match = re.search(r"[Pp]lease try again in ([\w\d.]+)", error_str)
    retry_info = f" Please try again in **{retry_match.group(1)}**." if retry_match else " Please try again in a few minutes."
    return (
        f"⚠️ **Rate limit reached.** The AI model has used its daily token quota.{retry_info}"
    )


def _error_message(e: Exception) -> str:
    """User-facing text for a failed query (rate limit vs. anything else)."""
    err_str = str(e)
    if isinstance(e, groq.RateLimitError) or "rate_limit" in err_str.lower() or "429" in err_str:
        return _rate_limit_message(err_str)
    return "⚠️ **Server error.** Something went wrong while answering your question. Please try again shortly."


# ── Chat history ────────────────────────────────────────────────────────────

def _save_chat(req: QueryRequest, result: dict):
    """Keep the finished turn in the permanent chat history (shown under "Past chats")."""
    try:
        chat_store.save_turn(
            project_id = req.project_id,
            session_id = req.session_id,
            question   = req.question,
            answer     = result.get("final_answer", ""),
            meta       = {
                "citations":           result.get("citations", []),
                "confidence":          result.get("confidence", 0.0),
                "confidence_detail":   result.get("confidence_detail", {}),
                "follow_up_questions": result.get("follow_up_questions", []),
            },
            scope      = result.get("scope_names") or [],
        )
    except Exception as e:
        logger.warning(f"Chat history write failed: {e}")


# ── Audit log ───────────────────────────────────────────────────────────────

def _save_audit(req: QueryRequest, result: dict):
    """Write every question + answer to the audit_logs table."""
    db = SessionLocal()
    try:
        # Real chunk ids (not citation numbers) so each answer can be traced
        # back to the exact evidence that produced it.
        chunk_ids = ",".join(
            str(c.get("chunk_id", "")) for c in result.get("citations", [])
        )
        db.add(
            models.AuditLog(
                project_id    = req.project_id,
                session_id    = req.session_id,
                question      = req.question,
                answer        = result.get("final_answer", ""),
                chunks_used   = chunk_ids,
                confidence    = result.get("confidence", 0.0),
                model_version = settings.GROQ_MODEL,
            )
        )
        db.commit()
    except Exception as e:
        logger.warning(f"Audit log write failed: {e}")
    finally:
        db.close()
