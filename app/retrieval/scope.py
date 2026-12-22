"""
Restricting a question to chosen documents.

The chat searches every document in the project by default. When the user ticks
specific documents, retrieval must only look inside those. This resolves the chosen
document ids to the set of chunk ids that belong to them, which the vector and keyword
indexes use to filter INSIDE the search (filtering afterwards would let a huge book fill
every result slot and leave a small deck with nothing).
"""
from dataclasses import dataclass, field
from typing import List, Optional, Set

from app.storage.db import SessionLocal
from app.storage import models


@dataclass
class Scope:
    doc_ids:   List[str] = field(default_factory=list)
    names:     List[str] = field(default_factory=list)
    chunk_ids: Set[str]  = field(default_factory=set)
    # the chosen documents with identical copies grouped together (same file = one group)
    groups:    List[List[str]] = field(default_factory=list)


def resolve_scope(project_id: str, doc_ids: Optional[List[str]]) -> Optional[Scope]:
    """
    None  -> no restriction (nothing chosen: search every document).
    Scope -> only these documents. Ids that belong to another project, do not exist, or are
             not indexed yet are ignored; if none are left the scope is empty (finds nothing).
    """
    wanted = [d for d in (doc_ids or []) if d]
    if not wanted:
        return None

    db = SessionLocal()
    try:
        docs = (
            db.query(models.Document)
            .filter(
                models.Document.project_id == project_id,
                models.Document.doc_id.in_(wanted),
                models.Document.status == "indexed",
            )
            .order_by(models.Document.upload_date)
            .all()
        )
        ids = [d.doc_id for d in docs]
        chunk_ids = set()
        if ids:
            chunk_ids = {cid for (cid,) in db.query(models.Chunk.chunk_id).filter(models.Chunk.doc_id.in_(ids))}
        groups: dict = {}
        for d in docs:
            groups.setdefault(d.content_hash or d.doc_id, []).append(d.doc_id)
        return Scope(doc_ids=ids, names=[d.filename for d in docs], chunk_ids=chunk_ids,
                     groups=list(groups.values()))
    finally:
        db.close()
