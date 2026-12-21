import json
import os

from fastapi import APIRouter, HTTPException

from app.storage.db import SessionLocal
from app.storage import models
from app.storage.index_rebuild import rebuild_project_indexes
from app.storage.locks import project_lock

router = APIRouter()


@router.get("/documents/guide")
def get_source_guide(doc_id: str):
    """Return the auto-generated summary and key topics for a document."""
    db = SessionLocal()
    try:
        guide = db.query(models.SourceGuide).filter_by(doc_id=doc_id).first()
        if not guide:
            raise HTTPException(status_code=404, detail="Source guide not found")
        return {
            "doc_id":     guide.doc_id,
            "summary":    guide.summary,
            "key_topics": json.loads(guide.key_topics or "[]"),
            "created_at": guide.created_at.isoformat(),
        }
    finally:
        db.close()


@router.get("/documents")
def list_documents(project_id: str):
    """
    Return all documents in a project.
    Auto-removes any whose PDF file was manually deleted from disk.
    """
    db = SessionLocal()
    try:
        docs = (
            db.query(models.Document)
            .filter_by(project_id=project_id)
            .order_by(models.Document.upload_date.desc())
            .all()
        )

        # ── Live sync: remove records for files deleted from disk ────────
        missing = [d for d in docs if d.file_path and not os.path.exists(d.file_path)]
        if missing:
            with project_lock(project_id):
                for doc in missing:
                    db.delete(doc)          # chunks + source guide cascade
                    docs.remove(doc)
                db.commit()
                # Indexes must no longer contain the deleted content
                rebuild_project_indexes(db, project_id)
        # ────────────────────────────────────────────────────────────────

        return [
            {
                "doc_id":      d.doc_id,
                "filename":    d.filename,
                "title":       d.title,
                "page_count":  d.page_count,
                "status":      d.status,
                "upload_date": d.upload_date.isoformat() if d.upload_date else None,
            }
            for d in docs
        ]
    finally:
        db.close()


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    """
    Delete a document and all its chunks from DB and disk.
    Rebuilds the FAISS and BM25 indexes from the remaining chunks
    so that deleted document's content is no longer searchable.
    """
    db = SessionLocal()
    try:
        doc = db.query(models.Document).filter_by(doc_id=doc_id).first()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        project_id = doc.project_id
        file_path  = doc.file_path

        # Hold the project write lock so an upload finishing at the same moment
        # cannot interleave with the index rebuild.
        with project_lock(project_id):
            # Contradictions that involve this document are meaningless without it
            db.query(models.Contradiction).filter(
                (models.Contradiction.doc_id_1 == doc_id) | (models.Contradiction.doc_id_2 == doc_id)
            ).delete(synchronize_session=False)
            db.delete(doc)                  # chunks + source guide cascade
            db.commit()

            # Drop the deleted document's vectors/keywords. Stored vectors are
            # re-used, so this does NOT re-embed the remaining documents.
            rebuild_project_indexes(db, project_id)

        # Remove the raw PDF last, once the database and indexes are consistent
        if file_path and os.path.exists(file_path):
            os.remove(file_path)

        return {"status": "deleted", "doc_id": doc_id}
    finally:
        db.close()
