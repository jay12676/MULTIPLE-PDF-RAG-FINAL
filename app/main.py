import os
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.storage.db import create_tables, SessionLocal
from app.storage.project_names import RULE as PROJECT_ID_RULE, InvalidProjectId, is_valid_project_id
from app.storage import models
from app.storage.bm25_store import bm25_store
from app.storage.index_rebuild import rebuild_project_indexes
from app.api.routes import upload, documents, jobs, query
from app.api.routes import contradictions, gaps, questions, insights, timeline, brief, chats, projects, evaluation

logger = logging.getLogger(__name__)

app = FastAPI(
    title="DocuMind API",
    description="Multi-PDF RAG backend — upload, index, query",
    version="1.0.0",
)

# Allow Streamlit (port 8501) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    """Create DB tables and sync DB with files on disk."""
    create_tables()
    _sync_deleted_files()
    _backfill_content_hashes()
    _upgrade_keyword_indexes()


def _backfill_content_hashes():
    """Fingerprint documents uploaded before duplicate detection existed (needs their PDF on disk)."""
    from app.storage.file_hash import sha256_file
    db = SessionLocal()
    try:
        todo = [d for d in db.query(models.Document).filter(models.Document.content_hash.is_(None)).all()
                if d.file_path and os.path.exists(d.file_path)]
        for doc in todo:
            doc.content_hash = sha256_file(doc.file_path)
        if todo:
            db.commit()
            logger.info(f"[startup] fingerprinted {len(todo)} existing document(s)")
    except Exception as e:
        db.rollback()
        logger.error(f"[startup] fingerprinting existing documents failed: {e}")
    finally:
        db.close()


def _sync_deleted_files():
    """
    Remove DB records for any document whose PDF file no longer exists on disk,
    then bring the FAISS + BM25 indexes of the affected projects back in line.
    """
    db = SessionLocal()
    try:
        affected_projects = set()

        for doc in db.query(models.Document).all():
            if doc.file_path and not os.path.exists(doc.file_path):
                logger.info(f"[sync] File missing on disk, removing from DB: {doc.filename}")
                affected_projects.add(doc.project_id)
                db.delete(doc)

        if affected_projects:
            db.commit()
            for pid in affected_projects:
                rebuild_project_indexes(db, pid)
    except Exception as e:
        logger.error(f"[sync] Startup sync failed: {e}")
        db.rollback()
    finally:
        db.close()


def _upgrade_keyword_indexes():
    """
    One-time upgrade: keyword indexes built with the old whitespace tokenizer are
    re-tokenised from the chunk text in SQLite. No re-embedding; takes well under a
    second per project. Projects that are already current are skipped.
    """
    db = SessionLocal()
    try:
        for (pid,) in db.query(models.Chunk.project_id).distinct().all():
            if bm25_store.is_outdated(pid):
                logger.info(f"[upgrade] re-tokenising keyword index for project {pid}")
                rebuild_project_indexes(db, pid)
    except Exception as e:
        logger.error(f"[upgrade] Keyword index upgrade failed: {e}")
        db.rollback()
    finally:
        db.close()


# Register routes
# Project names become folder names: refuse unsafe ones before any route runs.
@app.middleware("http")
async def reject_unsafe_project_ids(request: Request, call_next):
    for value in request.query_params.getlist("project_id"):
        if not is_valid_project_id(value):
            return JSONResponse(status_code=400, content={"detail": PROJECT_ID_RULE})
    return await call_next(request)


@app.exception_handler(InvalidProjectId)
async def invalid_project_id(_request: Request, exc: InvalidProjectId):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


app.include_router(upload.router,         tags=["Upload"])
app.include_router(documents.router,      tags=["Documents"])
app.include_router(jobs.router,           tags=["Jobs"])
app.include_router(query.router,          tags=["Query"])
app.include_router(contradictions.router, tags=["Contradictions"])
app.include_router(gaps.router,           tags=["Knowledge Gaps"])
app.include_router(questions.router,      tags=["Smart Questions"])
app.include_router(insights.router,       tags=["Insights"])
app.include_router(timeline.router,       tags=["Timeline"])
app.include_router(brief.router,          tags=["Brief"])
app.include_router(chats.router,          tags=["Chat history"])
app.include_router(projects.router,       tags=["Projects"])
app.include_router(evaluation.router,     tags=["Quality check"])


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}


@app.get("/ai/status", tags=["Health"])
def ai_status():
    """Which AI model is answering (the backup is "active" for 20 minutes after a switch), and
    whether the image model that describes charts has used up its daily requests."""
    from app.reasoning.llm import backup_status
    from app.ingestion.visuals import vision_limit_status
    return {**backup_status(), "vision": vision_limit_status()}
