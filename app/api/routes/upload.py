import os
import threading
import uuid
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import settings
from app.ingestion.convert import ConvertError, kind_of, title_of, to_pdf, unsupported_reason
from app.storage.db import SessionLocal
from app.storage import models
from app.storage.file_hash import sha256_bytes
from app.storage.project_names import RULE as PROJECT_ID_RULE, is_valid_project_id
from app.workers.tasks import ingest_pdf

router = APIRouter()

# "Is this file already here?" and "save it" must be one step, or a double click
# (two requests at the same instant) would both pass the check and store the file twice.
_register_lock = threading.Lock()

# PDFs, and Word / PowerPoint / text files (turned into a PDF on arrival, app/ingestion/convert.py).
# The type is decided by the file name and its first bytes, never by the label the browser sends.


@router.post("/upload")
def upload_pdfs(
    files: List[UploadFile] = File(...),
    project_id: str = Form(...),
):
    """
    Accepts one or more files and queues one Celery ingestion job per file.
    PDFs are stored as they are; .docx, .pptx, .xlsx, .csv, .txt and .md files are turned into a
    PDF first (one page per slide, each sheet as a table). Returns without waiting for processing.
    A file that cannot be used is listed under "rejected", with the reason in "rejected_why".

    A file that is byte-for-byte the same as one already in the project (whatever it is
    called) is NOT stored or processed again; it is reported under "duplicates" instead.
    A copy whose earlier upload failed does not count, so retrying a failed file works.

    Streamlit then polls GET /jobs/{job_id} to track each file's progress.
    """
    if not is_valid_project_id(project_id):
        raise HTTPException(status_code=400, detail=PROJECT_ID_RULE)

    accepted = []
    rejected = []
    rejected_why = {}
    duplicates = []
    db = SessionLocal()

    try:
        for file in files:
            content = file.file.read()

            # ── Validate: a PDF, or a file we can turn into one ──────────
            kind = kind_of(file.filename, content)
            if not kind:
                rejected.append(file.filename)
                rejected_why[file.filename] = unsupported_reason(file.filename)
                continue
            if kind == ".pdf" and content[:5] != b"%PDF-":
                rejected.append(file.filename)
                rejected_why[file.filename] = "this file is not really a PDF (it may be damaged)"
                continue

            # the same bytes uploaded again are a duplicate, whatever the type
            digest = sha256_bytes(content)

            with _register_lock:
                # ── Already uploaded? (same bytes, any file name) ─────────
                existing = (
                    db.query(models.Document)
                    .filter(
                        models.Document.project_id == project_id,
                        models.Document.content_hash == digest,
                        models.Document.status != "failed",
                    )
                    .order_by(models.Document.upload_date)
                    .first()
                )
                if existing is not None:
                    duplicates.append({
                        "filename":     file.filename,
                        "duplicate_of": existing.filename,
                        "doc_id":       existing.doc_id,
                    })
                    continue

                # ── Word / PowerPoint / text: make the PDF everything else reads ──
                if kind != ".pdf":
                    try:
                        content = to_pdf(content, file.filename)
                    except ConvertError as e:
                        rejected.append(file.filename)
                        rejected_why[file.filename] = str(e)
                        continue

                # ── Save file to disk ─────────────────────────────────────
                doc_id = str(uuid.uuid4())
                os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
                file_path = os.path.join(settings.UPLOAD_DIR, f"{doc_id}.pdf")
                with open(file_path, "wb") as f:
                    f.write(content)

                # ── Create document record in SQLite ──────────────────────
                doc = models.Document(
                    doc_id       = doc_id,
                    project_id   = project_id,
                    filename     = file.filename,
                    title        = title_of(file.filename),
                    file_path    = file_path,
                    content_hash = digest,
                    status       = "queued",
                )
                db.add(doc)
                db.commit()

            # ── Queue Celery background job ───────────────────────────
            task = ingest_pdf.delay(doc_id, file_path, project_id)

            accepted.append({
                "doc_id":   doc_id,
                "job_id":   task.id,
                "filename": file.filename,
            })

    finally:
        db.close()

    if not accepted and rejected and not duplicates:
        raise HTTPException(
            status_code=400,
            detail="No file could be used: " + "; ".join(
                f"{name}: {rejected_why.get(name, 'not supported')}" for name in rejected),
        )

    return {
        "accepted":       accepted,
        "rejected":       rejected,
        "rejected_why":   rejected_why,
        "duplicates":     duplicates,
        "document_count": len(accepted),
    }
