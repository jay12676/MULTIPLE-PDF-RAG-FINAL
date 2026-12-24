import json
import os
from datetime import datetime

from fastapi import APIRouter, HTTPException, Response

from app.storage.db import SessionLocal
from app.storage import models
from app.storage.index_rebuild import rebuild_project_indexes
from app.storage.locks import project_lock

router = APIRouter()

# A tables & charts reading normally takes minutes (the image model reads a few pictures a
# minute). Running longer than this, it probably stopped (e.g. the worker restarted).
VISUALS_STUCK_MINUTES = 30


def visuals_stuck(visuals, started, now=None) -> bool:
    """Has this reading been "running" far longer than normal? (no start time = from before
    start times were kept, so it can only be judged stuck)."""
    if visuals != "running":
        return False
    if started is None:
        return True
    return ((now or datetime.utcnow()) - started).total_seconds() > VISUALS_STUCK_MINUTES * 60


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

        # A file that is byte-identical to an earlier upload is a copy of it. The oldest one
        # is "the original"; a failed upload never counts (it is not really there).
        originals: dict = {}
        for d in sorted(docs, key=lambda d: (d.upload_date or datetime.min, d.doc_id)):
            if d.content_hash and d.status != "failed":
                originals.setdefault(d.content_hash, d)

        # Figures read only as "text in the picture" or caption (the image model was busy or
        # out of requests): the UI offers to describe them properly.
        from app.ingestion.visuals import figure_quality
        weak: dict = {}
        for doc_id, text in (db.query(models.Chunk.doc_id, models.Chunk.text)
                             .filter(models.Chunk.project_id == project_id,
                                     models.Chunk.section == "figure").all()):
            if figure_quality(text or "") != "vision":
                weak[doc_id] = weak.get(doc_id, 0) + 1

        def _copy_of(d):
            first = originals.get(d.content_hash) if d.content_hash else None
            return first.filename if first is not None and first.doc_id != d.doc_id else None

        return [
            {
                "doc_id":       d.doc_id,
                "filename":     d.filename,
                "title":        d.title,
                "page_count":   d.page_count,
                "status":       d.status,
                "upload_date":  d.upload_date.isoformat() if d.upload_date else None,
                "content_hash": d.content_hash,
                "visuals":      d.visuals,          # None (not read yet) | running | done
                "visuals_weak": weak.get(d.doc_id, 0),  # figures with no proper description yet
                "visuals_stuck": visuals_stuck(d.visuals, d.visuals_started),  # offer "Try again"?
                "duplicate_of": _copy_of(d),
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


# ── Page view: the cited sentence highlighted in the real PDF page ───────────

def _page_image(doc: "models.Document", page: int, quote: str, bbox, zoom: float) -> Response:
    from app.retrieval.page_view import render_page_view
    if not doc.file_path or not os.path.exists(doc.file_path):
        raise HTTPException(status_code=404, detail="The PDF file is no longer on disk")
    try:
        view = render_page_view(doc.file_path, page, quote=quote, bbox=bbox, zoom=zoom)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return Response(
        content=view.png,
        media_type="image/png",
        headers={
            "X-Page":      str(view.page_number),     # may be the next page if the quote ran on
            "X-Highlight": view.mode,                 # text | region | none
            "X-Coverage":  f"{view.coverage:.2f}",
            "X-Note":      view.note,
            "Cache-Control": "private, max-age=600",
        },
    )


@router.get("/chunks/{chunk_id}/page-image")
def chunk_page_image(chunk_id: str, quote: str = "", zoom: float = 1.5):
    """
    The page a citation comes from, as a PNG, with the quoted sentence highlighted.
    For a table or figure chunk the whole region is outlined instead.
    """
    db = SessionLocal()
    try:
        chunk = db.query(models.Chunk).filter_by(chunk_id=chunk_id).first()
        if not chunk:
            raise HTTPException(status_code=404, detail="Source not found (was the PDF deleted?)")
        doc = db.query(models.Document).filter_by(doc_id=chunk.doc_id).first()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        bbox = getattr(chunk, "bbox", None)
        # Without a quote, highlight the start of the chunk itself
        return _page_image(doc, chunk.page_number, quote or ("" if bbox else chunk.text[:600]), bbox, zoom)
    finally:
        db.close()


@router.get("/documents/{doc_id}/page-image")
def document_page_image(doc_id: str, page: int, quote: str = "", zoom: float = 1.5):
    """Any page of a document as a PNG, with `quote` highlighted if given (contradiction cards)."""
    db = SessionLocal()
    try:
        doc = db.query(models.Document).filter_by(doc_id=doc_id).first()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        return _page_image(doc, page, quote, None, zoom)
    finally:
        db.close()


@router.post("/documents/{doc_id}/visuals")
def read_document_visuals(doc_id: str, redo: bool = False):
    """
    Read the tables and figures of a document uploaded before this feature existed
    (new uploads do it automatically). `redo=true` reads them again WITHOUT losing anything:
    good chart descriptions are kept, only the weak ones (text or caption only) are read
    again, and replaced only if the image model now describes them. It also restarts a
    reading that got stuck. Runs in the background; poll GET /jobs/{job_id}.
    """
    from app.workers.tasks import read_visuals_task
    db = SessionLocal()
    try:
        doc = db.query(models.Document).filter_by(doc_id=doc_id).first()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        if doc.status != "indexed":
            raise HTTPException(status_code=409, detail="The document is not indexed yet")
        if doc.visuals == "running" and not redo:
            return {"status": "running", "doc_id": doc_id}      # redo=true restarts a stuck one
        if doc.visuals == "done" and not redo:
            return {"status": "done", "doc_id": doc_id}
        doc.visuals = "running"
        doc.visuals_started = datetime.utcnow()
        db.commit()
        try:
            task = read_visuals_task.delay(doc_id, redo)
        except Exception:
            doc.visuals = None
            db.commit()
            raise
        return {"status": "queued", "doc_id": doc_id, "job_id": task.id}
    finally:
        db.close()
