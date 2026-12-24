import json
import logging
import os
from datetime import datetime

import numpy as np

from app.workers.celery_app import celery_app
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.chunker import Chunker, search_text
from app.ingestion.visuals import describe_figures, find_visuals
from app.ingestion.embedder import embedder
from app.storage.vector_store import vector_store
from app.storage.bm25_store import bm25_store
from app.storage.db import SessionLocal
from app.storage.index_rebuild import rebuild_project_indexes
from app.storage.locks import project_lock
from app.storage import models
from app.reasoning.gap_graph import gap_chain
from app.reasoning.contradiction_graph import contradiction_chain
from app.config import settings
from app.reasoning.llm import make_llm

logger = logging.getLogger(__name__)

_llm = make_llm(
    temperature=0,
    max_tokens=512,
)

BATCH_SIZE = 512   # number of chunks embedded per forward pass


# ════════════════════════════════════════════════════════════════════════════
# MAIN TASK — ingest_pdf
# Completes as fast as possible (parse → chunk → embed → store).
# Post-processing (source guide, gaps, contradictions) is dispatched as
# separate async tasks so it never adds to the upload's perceived latency.
# ════════════════════════════════════════════════════════════════════════════

@celery_app.task(bind=True, name="ingest_pdf")
def ingest_pdf(self, doc_id: str, pdf_path: str, project_id: str):
    """
    Full ingestion pipeline for one PDF.
    Runs entirely in the background — FastAPI returns immediately after queuing.

    Progress updates are stored in Redis and polled by Streamlit:
        0%  → job received
        10% → parsing started
        35% → chunking done
        55% → embedding started
        85% → FAISS + BM25 stored
        95% → saving to SQLite
       100% → indexed (post-processing dispatched separately)

    Returns:
        { status, doc_id, pages, total_chunks }
    """
    db = SessionLocal()
    parser = PDFParser()
    chunker = Chunker()

    try:
        # ── 1. Mark document as processing ───────────────────────────────
        doc = db.query(models.Document).filter_by(doc_id=doc_id).first()
        if not doc:
            return {"status": "failed", "error": "Document not found in DB"}

        # Celery re-delivers a task if its worker died mid-run (acks_late). Never
        # index the same document twice.
        if doc.status == "indexed":
            logger.info(f"[ingest_pdf] doc_id={doc_id} already indexed — skipping duplicate delivery")
            return {"status": "indexed", "doc_id": doc_id, "pages": doc.page_count,
                    "total_chunks": 0, "duplicate": True}

        doc.status = "processing"
        db.commit()
        _progress(self, 10, "parsing")

        # ── 2. Parse PDF (parallel page processing) ───────────────────────
        pages = list(parser.parse(pdf_path))
        doc.page_count = len(pages)
        db.commit()

        _progress(self, 35, "chunking")

        # ── 3. Chunk into levels ──────────────────────────────────────────
        chunks = chunker.chunk_document(doc_id, pages)
        total_chunks = len(chunks)
        _progress(self, 50, "embedding")

        # ── 4. Embed everything (slow, CPU-bound) OUTSIDE the project lock ─
        # search reads each chunk with its heading (see chunker.search_text)
        all_texts = [search_text(c.text, c.section) for c in chunks]
        all_ids   = [c.chunk_id  for c in chunks]
        parts = []

        for i in range(0, total_chunks, BATCH_SIZE):
            parts.append(embedder.embed_texts(all_texts[i : i + BATCH_SIZE]))
            # progress moves from 50% to 80% while embedding
            _progress(self, 50 + int((i / total_chunks) * 30), "embedding")

        embeddings = (
            np.vstack(parts) if parts
            else np.zeros((0, embedder.DIMENSION), dtype=np.float32)
        )

        # ── 5. Write indexes + chunk rows + status as ONE atomic section ─
        # The project lock stops another upload, or a delete rebuilding the index,
        # from interleaving with these writes (see app/storage/locks.py).
        _progress(self, 82, "storing")
        with project_lock(project_id):
            # The document may have been deleted while we were working
            doc = db.query(models.Document).filter_by(doc_id=doc_id).first()
            if not doc:
                logger.info(f"[ingest_pdf] doc_id={doc_id} was deleted during processing — discarding")
                return {"status": "cancelled", "doc_id": doc_id}

            try:
                # Positions are assigned here, under the lock, so they can never collide
                faiss_positions = (
                    vector_store.add_batch(project_id, embeddings, all_ids)
                    if total_chunks else []
                )
                vector_store.flush(project_id)                 # one disk write
                bm25_store.add(project_id, all_texts, all_ids)
                _progress(self, 90, "saving")

                for chunk, faiss_idx in zip(chunks, faiss_positions):
                    db.add(
                        models.Chunk(
                            chunk_id    = chunk.chunk_id,
                            doc_id      = chunk.doc_id,
                            project_id  = project_id,
                            page_number = chunk.page_number,
                            level       = chunk.level,
                            section     = chunk.section,
                            text        = chunk.text,
                            word_count  = chunk.word_count,
                            faiss_idx   = faiss_idx,
                            bbox        = chunk.bbox,
                        )
                    )
                doc.status = "indexed"
                doc.headings = HEADINGS_DONE         # chunks carry their headings already
                # tables & figures are read next, in the background (read_visuals)
                doc.visuals = "running"
                doc.visuals_started = datetime.utcnow()
                db.commit()
            except Exception:
                db.rollback()
                # Indexes may now hold vectors that never got a database row —
                # resync them from SQLite so nothing orphaned stays searchable.
                try:
                    rebuild_project_indexes(db, project_id)
                except Exception as rebuild_exc:
                    logger.error(f"[ingest_pdf] index resync after failure also failed: {rebuild_exc}")
                raise

        _progress(self, 100, "indexed")

        logger.info(
            f"[ingest_pdf] doc_id={doc_id} pages={len(pages)} chunks={total_chunks}"
        )

        # ── 8. Dispatch post-processing as SEPARATE async tasks ───────────
        # These run after the main task completes — they do NOT block the
        # upload progress bar or add to the user-visible ingestion time.
        # Each task has its own retry logic and won't fail the main ingest.

        # 8a. Source guide (fast — 1 LLM call, ~2–5s)
        chunk_data = [{"chunk_id": c.chunk_id, "text": c.text, "level": c.level}
                      for c in chunks]
        run_source_guide.apply_async(
            args=[doc_id, chunk_data],
            countdown=1,          # start 1s after this task finishes
        )

        # 8a2. Tables & figures (the image model allows only a few pictures a minute,
        #      so this runs after indexing; the text is already searchable meanwhile)
        read_visuals_task.apply_async(args=[doc_id], countdown=2)

        # 8a3. Printed page / slide numbers ("slide 10" is not PDF page 10): local, no AI
        find_page_numbers.apply_async(args=[doc_id], countdown=2)

        # 8b. Knowledge gaps (moderate — ~15–30s)
        run_gaps_task.apply_async(
            args=[project_id],
            countdown=3,          # slight delay so source guide starts first
        )

        # 8c. Contradictions (slow — only when 2+ docs, ~20–40s)
        db2 = SessionLocal()
        indexed_count = (
            db2.query(models.Document)
            .filter_by(project_id=project_id, status="indexed")
            .count()
        )
        db2.close()
        if indexed_count >= 2:
            run_contradictions_task.apply_async(
                args=[project_id],
                countdown=5,      # let gaps start first to avoid rate-limit spikes
            )

        # 8d. Internal quality check (free: no AI), a few minutes later, once per burst
        try:
            schedule_check_after_upload(project_id)
        except Exception as e:
            logger.warning(f"[ingest_pdf] could not queue the quality check: {e}")

        return {
            "status":       "indexed",
            "doc_id":       doc_id,
            "pages":        len(pages),
            "total_chunks": total_chunks,
        }

    except Exception as exc:
        logger.error(f"[ingest_pdf] FAILED doc_id={doc_id} error={exc}")
        try:
            doc = db.query(models.Document).filter_by(doc_id=doc_id).first()
            if doc:
                doc.status = "failed"
                db.commit()
        except Exception:
            pass
        raise   # re-raise so Celery marks the task as FAILURE

    finally:
        db.close()


# ════════════════════════════════════════════════════════════════════════════
# POST-PROCESSING TASKS  (run asynchronously after main ingest completes)
# ════════════════════════════════════════════════════════════════════════════

@celery_app.task(
    name="run_source_guide",
    bind=True,
    max_retries=2,
    default_retry_delay=10,
    ignore_result=True,
)
def run_source_guide(self, doc_id: str, chunk_data: list):
    """
    Generate a 2-3 sentence summary + key topics for a document.
    Runs asynchronously — result is saved to DB when done.
    """
    try:
        db = SessionLocal()
        # Find the L1 chunk (document summary)
        l1_text = next(
            (c["text"] for c in chunk_data if c["level"] == 1),
            None,
        )
        if not l1_text or len(l1_text.split()) < 20:
            db.close()
            return

        prompt = (
            f"Read this document excerpt and return a JSON object with exactly two keys:\n"
            f"- \"summary\": a 2-3 sentence summary of what this document covers\n"
            f"- \"key_topics\": an array of 3-5 key topics or concepts discussed\n\n"
            f"Excerpt:\n{l1_text[:800]}\n\n"
            f"Return ONLY valid JSON, no markdown, no explanation."
        )
        resp = _llm.invoke(prompt)
        raw  = resp.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        data = json.loads(raw)
        summary    = data.get("summary", "")
        key_topics = json.dumps(data.get("key_topics", []))

        db.query(models.SourceGuide).filter_by(doc_id=doc_id).delete()
        db.add(models.SourceGuide(
            doc_id     = doc_id,
            summary    = summary,
            key_topics = key_topics,
        ))
        db.commit()
        db.close()
        logger.info(f"[source_guide] done for doc_id={doc_id}")

    except Exception as exc:
        logger.warning(f"[source_guide] failed for doc_id={doc_id}: {exc}")
        try:
            self.retry(exc=exc)
        except Exception:
            pass


@celery_app.task(
    name="run_gaps_task",
    bind=True,
    max_retries=1,
    default_retry_delay=30,
    ignore_result=True,
)
def run_gaps_task(self, project_id: str):
    """
    Auto-run the Knowledge Gap analysis. Runs async after ingest completes.
    """
    try:
        gap_chain.invoke({
            "project_id": project_id,
            "context":    "",
            "gaps":       [],
        })
        logger.info(f"[gaps] auto-run done for project={project_id}")
    except Exception as exc:
        logger.warning(f"[gaps] auto-run failed for project={project_id}: {exc}")
        if "daily request limit" in str(exc):     # waiting 30 s will not refill a per-day limit
            return
        try:
            self.retry(exc=exc)
        except Exception:
            pass


@celery_app.task(
    name="run_contradictions_task",
    bind=True,
    max_retries=1,
    default_retry_delay=30,
    ignore_result=True,
)
def run_contradictions_task(self, project_id: str):
    """
    Auto-run Contradiction Detection. Runs async after ingest completes.
    Only dispatched when 2+ docs are indexed.
    """
    try:
        result = contradiction_chain.invoke({
            "project_id":     project_id,
            "doc_chunks":     {},
            "contradictions": [],
            "scan":           {},
        })
        scan = (result or {}).get("scan") or {}
        if scan.get("checks_failed"):
            logger.warning(
                f"[contradictions] auto-run INCOMPLETE for project={project_id}: "
                f"{scan['checks_failed']} of {scan['checks_total']} comparison(s) could not run "
                f"({scan.get('reason') or 'unknown'}). Re-scan later from the Contradictions tab."
            )
        else:
            logger.info(f"[contradictions] auto-run done for project={project_id}")
    except Exception as exc:
        logger.warning(f"[contradictions] auto-run failed for project={project_id}: {exc}")
        try:
            self.retry(exc=exc)
        except Exception:
            pass


# ════════════════════════════════════════════════════════════════════════════
# TABLES & FIGURES for a document uploaded before they were read
# ════════════════════════════════════════════════════════════════════════════

def _describe_visuals(task, pdf_path: str, found: list, filename: str) -> list:
    """Describe the figures (image model, else OCR); tables pass through. Never raises."""
    def on_progress(done, total):
        if task is not None and total:
            _progress(task, 30 + int(50 * done / total), f"reading figures ({done} of {total})")

    try:
        return describe_figures(pdf_path, found, filename, on_progress)
    except Exception as e:
        logger.warning(f"[visuals] describing figures failed, keeping tables only: {e}")
        return [v for v in found if v.kind == "table"]


def _add_visual_chunks(db, project_id: str, doc_id: str, chunks: list) -> None:
    """Embed new chunks (tables, figures, short pages) and add them to the indexes and SQLite
    (caller holds the lock)."""
    if not chunks:
        return
    texts = [search_text(c.text, c.section) for c in chunks]
    embeddings = embedder.embed_texts(texts)
    positions = vector_store.add_batch(project_id, embeddings, [c.chunk_id for c in chunks])
    vector_store.flush(project_id)
    bm25_store.add(project_id, texts, [c.chunk_id for c in chunks])
    for chunk, faiss_idx in zip(chunks, positions):
        db.add(models.Chunk(
            chunk_id=chunk.chunk_id, doc_id=doc_id, project_id=project_id,
            page_number=chunk.page_number, level=chunk.level, section=chunk.section,
            text=chunk.text, word_count=chunk.word_count, faiss_idx=faiss_idx, bbox=chunk.bbox,
        ))


def _bbox_of(chunk) -> tuple:
    try:
        return tuple(float(v) for v in (chunk.bbox or "").split(","))
    except ValueError:
        return (0.0, 0.0, 0.0, 0.0)


def plan_visual_upgrade(old_chunks: list, fresh: list) -> tuple:
    """
    Which figures to read again when a document's tables & figures are read again.

    Returns (to_read, kept_good, old_tables_gone, new_tables):
      to_read          [(fresh figure, the weak old chunk it replaces or None)]: only figures
                       with no good description yet; a figure the image model already
                       described is never read again (that would spend its limited requests)
      kept_good        old figure chunks with a good description, kept as they are
      old_tables_gone  old table chunks no longer found (tables cost no AI: kept in sync)
      new_tables       fresh table items not stored yet
    """
    from app.ingestion.visuals import figure_quality, same_region
    old_figs = [c for c in old_chunks if c.section == "figure"]
    good = [c for c in old_figs if figure_quality(c.text) == "vision"]
    weak = [c for c in old_figs if figure_quality(c.text) != "vision"]

    def match(item, pool):
        return next((c for c in pool if c.page_number == item.page_number
                     and same_region(_bbox_of(c), item.bbox)), None)

    to_read = []
    for fig in (v for v in fresh if v.kind == "figure"):
        if match(fig, good) is None:
            to_read.append((fig, match(fig, weak)))

    old_tables = [c for c in old_chunks if c.section == "table"]
    fresh_tables = [v for v in fresh if v.kind == "table"]
    fresh_texts = {v.chunk_text() for v in fresh_tables}
    old_texts = {c.text for c in old_tables}
    return (to_read, good,
            [c for c in old_tables if c.text not in fresh_texts],
            [v for v in fresh_tables if v.chunk_text() not in old_texts])


def _improve_visuals(task, db, doc) -> dict:
    """
    "Read again" without losing anything: good figure descriptions are kept, only the weak
    ones (text-in-the-picture or caption only) are read again, and one is replaced only when
    the image model now describes it. If the image model is still out of requests, every
    old description stays exactly as it was.
    """
    import fitz
    doc_id, project_id, pdf_path, filename = doc.doc_id, doc.project_id, doc.file_path, doc.filename
    old = (db.query(models.Chunk)
           .filter(models.Chunk.doc_id == doc_id, models.Chunk.section.in_(["table", "figure"])).all())

    _progress(task, 5, "finding tables & figures")
    fresh = []
    pdf = fitz.open(pdf_path)
    try:
        for i, page in enumerate(pdf):
            scanned = len(page.get_text("text").strip()) < PDFParser.MIN_CHARS_FOR_DIGITAL
            fresh.extend(find_visuals(page, i + 1, is_scanned=scanned))
            if i % 25 == 0:
                _progress(task, 5 + int(25 * i / max(1, len(pdf))), "finding tables & figures")
    finally:
        pdf.close()

    to_read, kept_good, tables_gone, new_tables = plan_visual_upgrade(old, fresh)
    _progress(task, 30, f"reading {len(to_read)} figure(s) again")
    described = {id(v): v for v in _describe_visuals(task, pdf_path, [f for f, _ in to_read], filename)
                 if v.kind == "figure"}

    add_items, remove = list(new_tables), list(tables_gone)
    improved = added = still_weak = 0
    for fig, old_chunk in to_read:
        result = described.get(id(fig))
        if result is not None and result.source == "vision":
            add_items.append(result)              # better than before: replace the weak one
            if old_chunk is not None:
                remove.append(old_chunk)
                improved += 1
            else:
                added += 1
        elif old_chunk is None and result is not None:
            add_items.append(result)              # a figure not stored before (text or caption)
            added += 1
            still_weak += 1
        elif old_chunk is not None:
            still_weak += 1                       # no better reading: keep the old one as it is

    chunks = Chunker().visual_chunks(doc_id, add_items)
    _progress(task, 82, "saving")
    with project_lock(project_id):
        current = db.query(models.Document).filter_by(doc_id=doc_id).first()
        if not current:
            return {"status": "cancelled", "doc_id": doc_id}
        try:
            if remove:
                ids = [c.chunk_id for c in remove]
                db.query(models.Chunk).filter(models.Chunk.chunk_id.in_(ids)).delete(synchronize_session=False)
                db.commit()
                rebuild_project_indexes(db, project_id)       # stored vectors reused
            _add_visual_chunks(db, project_id, doc_id, chunks)
            current.visuals = "done"
            db.commit()
        except Exception:
            db.rollback()
            try:
                rebuild_project_indexes(db, project_id)
            except Exception as rebuild_exc:
                logger.error(f"[read_visuals] index resync after failure also failed: {rebuild_exc}")
            raise

    _progress(task, 100, "done")
    summary = {"status": "done", "doc_id": doc_id, "kept": len(kept_good), "improved": improved,
               "added": added, "still_weak": still_weak,
               "tables_added": len(new_tables), "tables_removed": len(tables_gone)}
    logger.info(f"[read_visuals] {filename} read again: kept {len(kept_good)} good description(s), "
                f"improved {improved}, added {added}, {still_weak} still text-only")
    return summary


@celery_app.task(bind=True, name="read_visuals")
def read_visuals_task(self, doc_id: str, redo: bool = False):
    """
    Read the tables and figures of an already-indexed document and add them as new chunks.
    The document's text chunks are not touched; nothing is re-embedded except the new chunks.
    redo=True: read them again without losing anything (see _improve_visuals).
    """
    import fitz
    db = SessionLocal()
    try:
        doc = db.query(models.Document).filter_by(doc_id=doc_id).first()
        if not doc or doc.status != "indexed":
            return {"status": "skipped", "reason": "document not indexed"}
        if redo:
            return _improve_visuals(self, db, doc)
        if doc.visuals == "done":
            return {"status": "done", "doc_id": doc_id, "added": 0, "already": True}
        project_id, pdf_path, filename = doc.project_id, doc.file_path, doc.filename

        # An identical copy whose tables & figures were already read: reuse them (no AI)
        original = None
        if doc.content_hash:
            original = (db.query(models.Document)
                        .filter(models.Document.project_id == project_id,
                                models.Document.content_hash == doc.content_hash,
                                models.Document.doc_id != doc_id,
                                models.Document.visuals == "done")
                        .first())
        found = []
        if original is not None:
            from app.ingestion.visuals import VisualItem
            for c in (db.query(models.Chunk)
                      .filter(models.Chunk.doc_id == original.doc_id,
                              models.Chunk.section.in_(["table", "figure"])).all()):
                bbox = tuple(float(v) for v in (c.bbox or "0,0,0,0").split(","))
                found.append(VisualItem(c.page_number, c.section, bbox, text=c.text, source="copy"))
            logger.info(f"[read_visuals] {filename}: same file as {original.filename}, "
                        f"reusing its {len(found)} table/figure chunk(s)")
        _progress(self, 5, "finding tables & figures")
        pdf = fitz.open(pdf_path) if original is None else None
        try:
            for i, page in enumerate(pdf or []):
                scanned = len(page.get_text("text").strip()) < PDFParser.MIN_CHARS_FOR_DIGITAL
                found.extend(find_visuals(page, i + 1, is_scanned=scanned))
                if i % 25 == 0:
                    _progress(self, 5 + int(25 * i / max(1, len(pdf))), "finding tables & figures")
        finally:
            if pdf is not None:
                pdf.close()

        _progress(self, 30, "reading tables & figures")
        if original is None:
            chunks = Chunker().visual_chunks(doc_id, _describe_visuals(self, pdf_path, found, filename))
        else:
            chunks = []
            for v in found:                      # copied chunks already hold their final text
                c = Chunker()._make_chunk(doc_id, v.page_number, 3, v.kind, v.text)
                c.bbox = v.bbox_str
                chunks.append(c)

        _progress(self, 82, "embedding")
        with project_lock(project_id):
            doc = db.query(models.Document).filter_by(doc_id=doc_id).first()
            if not doc:
                return {"status": "cancelled", "doc_id": doc_id}
            try:
                _add_visual_chunks(db, project_id, doc_id, chunks)
                doc.visuals = "done"
                db.commit()
            except Exception:
                db.rollback()
                try:
                    rebuild_project_indexes(db, project_id)
                except Exception as rebuild_exc:
                    logger.error(f"[read_visuals] index resync after failure also failed: {rebuild_exc}")
                raise

        _progress(self, 100, "done")
        n_tables = sum(1 for c in chunks if c.section == "table")
        logger.info(f"[read_visuals] {filename}: added {len(chunks)} chunk(s) "
                    f"({n_tables} table part(s), {len(chunks) - n_tables} figure(s))")
        return {"status": "done", "doc_id": doc_id, "added": len(chunks),
                "tables": n_tables, "figures": len(chunks) - n_tables}
    except Exception:
        # let the user try again: "running" must not stick after a failure
        try:
            db.rollback()
            d = db.query(models.Document).filter_by(doc_id=doc_id).first()
            if d and d.visuals == "running":
                d.visuals = None
                db.commit()
        except Exception:
            pass
        raise
    finally:
        db.close()


def docs_with_weak_charts(db, project_ids=None) -> list:
    """
    [(document, number of weak charts)] for indexed documents whose tables & figures were read
    but some charts got only their text (the image model was busy or out of requests).
    Fewest weak charts first, so the most documents get finished with the requests there are.
    """
    from app.ingestion.visuals import figure_quality
    docs = db.query(models.Document).filter(models.Document.status == "indexed",
                                            models.Document.visuals == "done")
    if project_ids is not None:
        docs = docs.filter(models.Document.project_id.in_(list(project_ids)))
    docs = {d.doc_id: d for d in docs.all()}
    if not docs:
        return []
    weak: dict = {}
    for doc_id, text in (db.query(models.Chunk.doc_id, models.Chunk.text)
                         .filter(models.Chunk.doc_id.in_(list(docs)), models.Chunk.section == "figure").all()):
        if figure_quality(text or "") != "vision":
            weak[doc_id] = weak.get(doc_id, 0) + 1
    return sorted(((docs[i], n) for i, n in weak.items()), key=lambda p: (p[1], p[0].filename or ""))


@celery_app.task(name="improve_weak_charts", ignore_result=True)
def improve_weak_charts_task(project_ids=None) -> dict:
    """
    Every night: "Describe them properly" for every document that still has weak charts, so
    nobody has to click it. Each document is read again the safe way (_improve_visuals: good
    descriptions are kept, a chart changes only if the image model now describes it), at most
    MAX_VISION_FIGURES charts per document. It stops as soon as the image model reports its
    daily limit, and goes on the next night, until every chart is described.
    """
    import time
    from app.ingestion.visuals import vision_limit_status
    if not settings.VISION_MODEL:
        return {"status": "skipped", "reason": "no image model"}
    started = time.time()
    db = SessionLocal()
    done: list = []
    try:
        todo = docs_with_weak_charts(db, project_ids)
        if not todo:
            logger.info("[charts] nightly: every chart is described already")
            return {"status": "done", "documents": []}
        logger.info(f"[charts] nightly: {len(todo)} document(s) with weak charts, "
                    f"{sum(n for _, n in todo)} chart(s) in all")
        for doc, n in todo:
            limit = vision_limit_status()
            if limit["daily_limit"] and (limit["since"] or 0) >= started:
                logger.info("[charts] nightly: the image model used up its day; the rest goes on tomorrow")
                break
            doc_id = doc.doc_id
            current = db.query(models.Document).filter_by(doc_id=doc_id).first()
            if current is None or current.visuals != "done":     # deleted, or being read right now
                continue
            current.visuals, current.visuals_started = "running", datetime.utcnow()
            db.commit()
            try:
                summary = _improve_visuals(None, db, current)
            except Exception as e:
                logger.warning(f"[charts] nightly: {doc.filename} failed, kept as it was: {e}")
                db.rollback()
                summary = {"status": "failed", "doc_id": doc_id}
            finally:
                again = db.query(models.Document).filter_by(doc_id=doc_id).first()
                if again is not None and again.visuals == "running":
                    again.visuals = "done"                         # nothing may stay "running"
                    db.commit()
            summary["filename"], summary["weak_before"] = doc.filename, n
            done.append(summary)
        return {"status": "done", "documents": done}
    finally:
        db.close()


# ════════════════════════════════════════════════════════════════════════════
# QUALITY CHECK (app/evaluation)
# ════════════════════════════════════════════════════════════════════════════

@celery_app.task(bind=True, name="generate_eval_set")
def generate_eval_set_task(self, project_id: str, per_doc: int = 4):
    """Create the project's test questions with the AI (about 1 request per 4 questions)."""
    from app.evaluation.golden_set import generate_set
    _progress(self, 10, "writing test questions")
    data = generate_set(project_id, per_doc=per_doc)
    return {"status": "done", "questions": len(data["questions"])}


@celery_app.task(bind=True, name="run_eval")
def run_eval_task(self, project_id: str, with_answers: bool = False, limit=None):
    """Run the quality check; the report is saved in data/eval/<project>/reports/."""
    from app.evaluation.runner import run
    _progress(self, 2, "checking")

    def on_progress(done, total):
        _progress(self, int(100 * done / max(1, total)) - 1, f"question {done} of {total}")

    report = run(project_id, with_answers=with_answers, limit=limit, progress=on_progress)
    return {"status": "done", "summary": report["summary"]}


# ── Automatic, internal quality checks (never shown to users) ───────────────
# Scheduled in app/workers/celery_app.py (beat_schedule). A score that drops by 10 points
# or more is written to the log ("[QUALITY ALERT]") and to data/eval/alerts.log.

def projects_with_tests() -> list:
    """Projects that have test questions (only those can be checked)."""
    from app.evaluation.golden_set import EVAL_DIR
    if not os.path.isdir(EVAL_DIR):
        return []
    return sorted(p for p in os.listdir(EVAL_DIR)
                  if os.path.isfile(os.path.join(EVAL_DIR, p, "golden_set.json")))


def _search_check(project_id: str, why: str) -> dict:
    """The free search check (no AI requests) and an alert for any score that fell."""
    from app.evaluation import metrics
    from app.evaluation.alerts import find_drops, raise_alerts
    from app.evaluation.runner import run
    report = run(project_id, with_answers=False)
    raise_alerts(project_id, f"search check ({why})",
                 find_drops(report.get("change"), metrics.HEADLINE, report.get("summary")))
    return report["summary"]


# ── Section headings for documents indexed before chunks knew them ─────────────

# Document.headings: NULL = indexed before headings; "done" = headings, but section labels
# from before they stopped after MAX_HEADING_PAGES; "labels-2" = before short pages were kept
# (Chunker.MIN_PAGE_WORDS); HEADINGS_DONE = current.
HEADINGS_DONE = "labels-3"


def plan_short_pages(chunker: Chunker, page_texts: list, old_chunks: list) -> list:
    """
    [(page, text, section label)] for the short pages a new upload would keep as a passage
    (a slide with a title and a few bullets) but this older document has no passage for.
    Only pages with no stored paragraph chunk at all, so nothing is ever stored twice.
    """
    covered = {c.page_number for c in old_chunks
               if c.level == 3 and c.section not in ("table", "figure")}
    sections = chunker._detect_sections(page_texts) if page_texts else []
    windows = chunker.page_windows(page_texts)
    per_page: dict = {}
    for page, _, _ in windows:
        per_page[page] = per_page.get(page, 0) + 1
    out = []
    for page, window, heading in windows:
        words = len(window.split())
        if (page not in covered and per_page[page] == 1
                and chunker.MIN_PAGE_WORDS <= words <= 20):
            out.append((page, window, heading or chunker._section_for_page(page, sections)))
    return out


def plan_label_fixes(chunker: Chunker, page_texts: list, old_chunks: list) -> dict:
    """
    {chunk_id: label} for stored paragraph chunks whose section LABEL is out of date but whose
    search text stays the same (e.g. "bibliography" -> "main" on a chapter: both are left out of
    search text). These need only a database update, no re-embedding.
    """
    sections = chunker._detect_sections(page_texts) if page_texts else []
    label_at = {(page, window.strip()): heading or chunker._section_for_page(page, sections)
                for page, window, heading in chunker.page_windows(page_texts)}
    fixes = {}
    for c in old_chunks:
        if c.level != 3 or c.section in ("table", "figure"):
            continue
        label = label_at.get((c.page_number, (c.text or "").strip()))
        if label and label != c.section and search_text(c.text, label) == search_text(c.text, c.section):
            fixes[c.chunk_id] = label
    return fixes


def plan_heading_upgrade(chunker: Chunker, page_texts: list, old_chunks: list) -> dict:
    """
    {chunk_id: heading} for the stored paragraph chunks whose heading is now known.
    The pages are cut into windows exactly as when they were indexed, so a stored chunk
    is found by its page and text. A chunk that cannot be matched (an OCR page, a
    different chunk size back then) keeps its label: nothing is guessed.
    """
    heading_at = {(page, window.strip()): heading
                  for page, window, heading in chunker.page_windows(page_texts) if heading}
    changes = {}
    for c in old_chunks:
        if c.level != 3 or c.section in ("table", "figure"):
            continue
        heading = heading_at.get((c.page_number, (c.text or "").strip()))
        # only chunks whose search text really changes (they are re-embedded)
        if heading and search_text(c.text, heading) != search_text(c.text, c.section):
            changes[c.chunk_id] = heading
    return changes


@celery_app.task(bind=True, name="add_section_headings")
def add_section_headings(self, doc_id: str) -> dict:
    """
    One-time upgrade of an older document: give its chunks their headings and re-embed
    just those chunks (no AI requests). Chunk ids stay the same, so citations in saved
    chats and alerts keep working.
    """
    import fitz
    db = SessionLocal()
    try:
        doc = db.query(models.Document).filter_by(doc_id=doc_id).first()
        if not doc or doc.status != "indexed" or doc.headings == HEADINGS_DONE:
            return {"status": "skipped", "doc_id": doc_id}
        project_id = doc.project_id
        pdf = fitz.open(doc.file_path)
        try:
            # the same text the parser stored for digital pages (OCR pages will not match)
            page_texts = [(i + 1, page.get_text("text").strip()) for i, page in enumerate(pdf)]
        finally:
            pdf.close()
        page_texts = [(n, t) for n, t in page_texts if t]
        old = db.query(models.Chunk).filter(models.Chunk.doc_id == doc_id, models.Chunk.level == 3).all()
        chunker = Chunker()
        changes = plan_heading_upgrade(chunker, page_texts, old)
        labels = {cid: label for cid, label in plan_label_fixes(chunker, page_texts, old).items()
                  if cid not in changes}
        short = [chunker._make_chunk(doc_id, page, 3, label, text)
                 for page, text, label in plan_short_pages(chunker, page_texts, old)]

        with project_lock(project_id):
            current = db.query(models.Document).filter_by(doc_id=doc_id).first()
            if not current:
                return {"status": "cancelled", "doc_id": doc_id}
            try:
                for c in old:                    # label only: same search text, no re-embedding
                    if c.chunk_id in labels:
                        c.section = labels[c.chunk_id]
                if changes:
                    for c in old:
                        if c.chunk_id in changes:
                            c.section = changes[c.chunk_id]
                    db.commit()
                    # drop the changed chunks from both indexes; the rebuild adds them
                    # back with their heading (stored vectors of all others are reused)
                    keep = {cid for (cid,) in db.query(models.Chunk.chunk_id)
                            .filter(models.Chunk.project_id == project_id)} - set(changes)
                    vector_store.retain(project_id, keep)
                    bm25_store.retain(project_id, keep)
                    rebuild_project_indexes(db, project_id)
                if short:                        # only the new passages are embedded
                    _add_visual_chunks(db, project_id, doc_id, short)
                current.headings = HEADINGS_DONE
                db.commit()
            except Exception:
                db.rollback()
                rebuild_project_indexes(db, project_id)
                raise
        logger.info(f"[headings] {doc.filename}: {len(changes)} chunk(s) now carry their section heading, "
                    f"{len(labels)} section label(s) corrected, {len(short)} short page(s) now searchable")
        return {"status": "done", "doc_id": doc_id, "updated": len(changes), "relabelled": len(labels),
                "short_pages": len(short)}
    finally:
        db.close()


@celery_app.task(name="upgrade_old_documents", ignore_result=True)
def upgrade_old_documents() -> int:
    """Queue the one-time upgrades (headings, printed page numbers) for older documents."""
    # The worker can start before the backend has added new columns to the database (each
    # start brings the tables up to date, and doing it twice is harmless), so do it here too.
    from app.storage.db import create_tables
    create_tables()
    db = SessionLocal()
    try:
        indexed = models.Document.status == "indexed"
        ids = [d for (d,) in db.query(models.Document.doc_id)
               .filter(indexed, (models.Document.headings.is_(None))
                       | (models.Document.headings != HEADINGS_DONE))]
        unnumbered = [d for (d,) in db.query(models.Document.doc_id)
                      .filter(indexed, models.Document.page_numbers.is_(None))]
    finally:
        db.close()
    for doc_id in ids:
        add_section_headings.delay(doc_id)
    for doc_id in unnumbered:
        find_page_numbers.delay(doc_id)
    if ids:
        logger.info(f"[headings] upgrading {len(ids)} older document(s)")
    if unnumbered:
        logger.info(f"[page numbers] reading the printed page numbers of {len(unnumbered)} document(s)")
    return len(ids) + len(unnumbered)


@celery_app.task(name="find_page_numbers", ignore_result=True)
def find_page_numbers(doc_id: str) -> None:
    """Store the document's printed page / slide numbers (local work, no AI requests)."""
    from app.ingestion.page_numbers import printed_numbers, to_json
    db = SessionLocal()
    try:
        doc = db.query(models.Document).filter_by(doc_id=doc_id).first()
        if doc is None or not doc.file_path or not os.path.exists(doc.file_path):
            return
        try:
            numbers = printed_numbers(doc.file_path)
        except Exception as e:                   # an odd PDF: just no printed numbers
            logger.warning(f"[page numbers] {doc.filename}: {e}")
            numbers = {}
        doc.page_numbers = to_json(numbers)
        db.commit()
        logger.info(f"[page numbers] {doc.filename}: {len(numbers)} of {doc.page_count or '?'} "
                    f"pages show a printed number")
    finally:
        db.close()


from celery.signals import worker_ready


@worker_ready.connect
def _upgrade_on_start(**_):
    try:
        upgrade_old_documents.delay()
    except Exception as e:                       # never stop the worker from starting
        logger.warning(f"[headings] could not queue the upgrade of older documents: {e}")


@celery_app.task(name="quality_nightly", ignore_result=True)
def quality_nightly_task():
    """Every night: the free search check of every project that has test questions."""
    for project_id in projects_with_tests():
        try:
            summary = _search_check(project_id, "nightly")
            logger.info(f"[quality] nightly search check of {project_id}: {summary}")
        except Exception as e:
            logger.warning(f"[quality] nightly search check of {project_id} failed: {e}")


@celery_app.task(name="quality_weekly_ragas", ignore_result=True)
def quality_weekly_ragas_task():
    """Once a week: the RAGAS check (a few questions, to spare the daily AI limits)."""
    from app.evaluation.ragas_eval import format_report, run_ragas
    for project_id in projects_with_tests():
        try:
            logger.info("[quality] " + format_report(run_ragas(project_id)))
        except Exception as e:
            logger.warning(f"[quality] weekly RAGAS check of {project_id} failed: {e}")


@celery_app.task(name="quality_after_upload", ignore_result=True)
def quality_after_upload_task(project_id: str):
    """A few minutes after new PDFs: did adding them make search worse for the old questions?"""
    try:
        _search_check(project_id, "after an upload")
    except Exception as e:
        logger.warning(f"[quality] search check after upload of {project_id} failed: {e}")


def schedule_check_after_upload(project_id: str, delay: int = 300) -> bool:
    """
    Queue one search check for the project, `delay` seconds from now. Several uploads in a
    row share one check (a Redis key holds the slot). Returns True when a check was queued.
    """
    if not settings.AUTO_QUALITY_CHECKS or project_id not in projects_with_tests():
        return False
    try:
        import redis
        slot = redis.Redis.from_url(settings.REDIS_URL).set(
            f"quality-after-upload:{project_id}", 1, nx=True, ex=delay)
        if not slot:
            return False                 # a check is already waiting for this project
    except Exception:
        pass                              # Redis trouble: just queue it
    quality_after_upload_task.apply_async(args=[project_id], countdown=delay)
    return True


@celery_app.task(bind=True, name="run_ragas")
def run_ragas_task(self, project_id: str, limit=None):
    """The RAGAS check on demand (POST /eval/ragas/run); report in data/eval/<project>/ragas/."""
    from app.evaluation.ragas_eval import run_ragas
    _progress(self, 2, "answering")

    def on_progress(done, total):
        stage = "scoring with RAGAS" if done >= total - 1 else f"question {done} of {total - 1}"
        _progress(self, int(100 * done / max(1, total)) - 1, stage)

    report = run_ragas(project_id, limit=limit, progress=on_progress)
    return {"status": "done", "summary": report["summary"], "alerts": report["alerts"]}


# ── Helper ─────────────────────────────────────────────────────────────────

def _progress(task, percent: int, stage: str):
    """Push a progress update into Redis so GET /jobs/{id} can return it."""
    if task is None:                     # run by the nightly job: nobody is watching a progress bar
        return
    task.update_state(
        state="PROGRESS",
        meta={"progress": percent, "stage": stage},
    )
