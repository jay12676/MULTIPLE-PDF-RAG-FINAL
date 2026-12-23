"""
One shared way to bring a project's search indexes back in line with the chunks
stored in SQLite. Replaces three copy-pasted "wipe and re-embed everything"
blocks (delete document, list documents, startup sync).

It is FAST: vectors and tokens that are already stored are re-used (read back out
of the existing indexes), so deleting a document no longer re-embeds the rest of
the project. Only chunks that somehow have no stored vector are embedded again.
"""
import logging

from sqlalchemy.orm import Session

from app.storage import models
from app.storage.bm25_store import bm25_store
from app.storage.locks import project_lock
from app.storage.vector_store import vector_store

logger = logging.getLogger(__name__)

EMBED_BATCH = 512


def rebuild_project_indexes(db: Session, project_id: str) -> int:
    """
    Make FAISS + BM25 contain exactly the chunks that exist in SQLite for this
    project, and refresh every chunk's `faiss_idx`. Returns the chunk count.

    Takes the project write lock itself (re-entrant, so callers that already
    hold it are fine).
    """
    with project_lock(project_id):
        rows = (
            db.query(models.Chunk.chunk_id, models.Chunk.text, models.Chunk.section)
            .filter(models.Chunk.project_id == project_id)
            .all()
        )
        if not rows:
            vector_store.delete_project(project_id)
            bm25_store.delete_project(project_id)
            return 0

        from app.ingestion.chunker import search_text     # what search reads: heading + text
        texts = {cid: search_text(text, section) for cid, text, section in rows}

        # ── Vectors: keep what is stored, embed only what is missing ─────────
        positions, missing = vector_store.retain(project_id, set(texts))
        if missing:
            logger.info(f"[rebuild] {project_id}: re-embedding {len(missing)} chunk(s) without a stored vector")
            from app.ingestion.embedder import embedder   # lazy: loads the model only if needed
            for i in range(0, len(missing), EMBED_BATCH):
                ids = missing[i:i + EMBED_BATCH]
                embeddings = embedder.embed_texts([texts[c] for c in ids])
                positions.update(zip(ids, vector_store.add_batch(project_id, embeddings, ids)))
            vector_store.flush(project_id)

        db.bulk_update_mappings(
            models.Chunk,
            [{"chunk_id": cid, "faiss_idx": pos} for cid, pos in positions.items()],
        )
        db.commit()

        # ── Keywords: same idea ─────────────────────────────────────────────
        if bm25_store.is_outdated(project_id):
            # Built with an older tokenizer: re-tokenise from the stored text (no embedding)
            n = bm25_store.rebuild(project_id, texts)
            logger.info(f"[rebuild] {project_id}: keyword index re-tokenised ({n} chunks)")
        else:
            kept = bm25_store.retain(project_id, set(texts))
            lacking = [cid for cid in texts if cid not in kept]
            if lacking:
                bm25_store.add(project_id, [texts[c] for c in lacking], lacking)

        logger.info(f"[rebuild] {project_id}: indexes now hold {len(rows)} chunk(s)")
        return len(rows)
