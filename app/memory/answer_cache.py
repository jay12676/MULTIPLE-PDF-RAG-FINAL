"""
Instant answers for repeated questions.

When the same question is asked again about the same documents, the saved answer comes back
in about a second, without searching or calling the AI (so it does not use the daily limit).

A saved answer is used only when all of these hold:
  - it is the same question, or the same question worded differently: "Explain LPCMCI",
    "What is LPCMCI?" and "Tell me about LPCMCI" all have the signature "lpcmci" (see
    signature(): only wording words are dropped, the other words must match in order)
  - the question means the same on its own: one that leans on the conversation ("why?",
    "explain that more simply") is never answered from here
  - the same PDFs are ticked in "Use these PDFs"
  - the documents have not changed since: the key holds a fingerprint of every stored passage
    of those documents, so an upload, a delete or charts read again make a new key
  - it was a good answer: it has sources, at least 50% confidence and the answer check did
    not find it unsupported; errors and "not in your documents" answers are never kept

Kept in Redis for ANSWER_CACHE_DAYS (7). A Redis problem only means no instant answer.
"""
import hashlib
import json
import logging
import re
import time
from typing import List, Optional

from app.config import settings

logger = logging.getLogger(__name__)

PREFIX = "answer:"
MIN_CONFIDENCE = 0.5


def _redis():
    import redis
    return redis.Redis.from_url(settings.REDIS_URL, socket_timeout=2, socket_connect_timeout=2)


def normalize(question: str) -> str:
    """'  What is on PAGE 1 ?' and 'what is on page 1' are the same question."""
    q = re.sub(r"\s+", " ", (question or "").strip().lower())
    return q.rstrip(" ?!.").strip()


# Words that only shape the wording of a question, not what it asks. Everything else counts,
# in order: how / why / when / where / who / which, not / no / without, and / or, briefly /
# detail / simply, numbers and every topic word. So "advantages" vs "disadvantages", "A cause
# B" vs "B cause A", "how" vs "why", "slide 10" vs "slide 11" stay different questions.
FORM_WORDS = frozenset("""
a an the is are was were be been being do does did can could would will shall should may might
i me my you your we us our please kindly just tell explain describe what whats give show shows
say says said mean means meaning about of on in at to for from by with into regarding
there here let know want like need help find out list provide summarize summarise summary
""".split())


def _stem(word: str) -> str:
    """'charts' -> 'chart', 'studies' -> 'study', 'pearl's' -> 'pearl' (light, on purpose)."""
    if word.endswith("'s"):
        word = word[:-2]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def signature(question: str) -> str:
    """What the question asks, without its wording: "Explain slide 10" -> "slide 10"."""
    raw = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", (question or "").replace("’", "'"))
    # a capital "A" on its own is a name ("Does A cause B?"), not the word "a"
    words = ["var-a" if w == "A" else w.lower() for w in raw]
    kept = [_stem(w) for w in words if w not in FORM_WORDS and _stem(w) not in FORM_WORDS]
    return " ".join(kept) or normalize(question)


def can_use(question: str, history: List[dict]) -> bool:
    """False when the question depends on the conversation, or the cache is switched off."""
    if not settings.ANSWER_CACHE or not normalize(question):
        return False
    from app.reasoning.nodes.query_contextualizer import needs_context
    return not needs_context(question, history or [])


def fingerprint(project_id: str, doc_ids: Optional[List[str]]) -> str:
    """A short hash of every stored passage of the documents asked about ('' if none)."""
    from app.storage import models
    from app.storage.db import SessionLocal
    db = SessionLocal()
    try:
        rows = db.query(models.Chunk.chunk_id).filter(models.Chunk.project_id == project_id)
        if doc_ids:
            rows = rows.filter(models.Chunk.doc_id.in_(list(doc_ids)))
        ids = sorted(r[0] for r in rows.all())
    finally:
        db.close()
    if not ids:
        return ""
    return hashlib.sha1("\n".join(ids).encode()).hexdigest()[:16]


def key(project_id: str, question: str, doc_ids: Optional[List[str]], content_print: str, top_k: int = 20) -> str:
    scope = ",".join(sorted(d for d in (doc_ids or []) if d))
    raw = json.dumps([project_id, signature(question), scope, content_print, top_k])
    return f"{PREFIX}{project_id}:{hashlib.sha1(raw.encode()).hexdigest()}"


def worth_keeping(answer: str, citations: list, confidence: float, detail: Optional[dict]) -> bool:
    if not (answer or "").strip() or answer.lstrip().startswith("⚠️"):
        return False
    if not citations or (confidence or 0) < MIN_CONFIDENCE:
        return False
    return (detail or {}).get("verdict") != "unsupported"


def get(cache_key: str) -> Optional[dict]:
    """The saved answer, or None (nothing saved, cache off, or Redis unreachable)."""
    if not cache_key or not settings.ANSWER_CACHE:
        return None
    try:
        raw = _redis().get(cache_key)
    except Exception as e:
        logger.warning(f"[answer cache] lookup failed, answering normally: {e}")
        return None
    if not raw:
        return None
    try:
        entry = json.loads(raw)
    except ValueError:
        return None
    return entry if isinstance(entry, dict) and entry.get("answer") else None


def put(cache_key: str, result: dict) -> bool:
    """Keep a finished answer (only a good one). True when it was kept."""
    if not cache_key or not settings.ANSWER_CACHE:
        return False
    answer = result.get("final_answer", "")
    if not worth_keeping(answer, result.get("citations") or [], result.get("confidence") or 0.0,
                         result.get("confidence_detail")):
        return False
    entry = {
        "answer":              answer,
        "citations":           result.get("citations") or [],
        "confidence":          result.get("confidence") or 0.0,
        "confidence_detail":   result.get("confidence_detail") or {},
        "follow_up_questions": result.get("follow_up_questions") or [],
        "scope_names":         result.get("scope_names") or [],
        "saved_at":            time.time(),
    }
    try:
        _redis().set(cache_key, json.dumps(entry), ex=max(1, int(settings.ANSWER_CACHE_DAYS * 86400)))
        return True
    except Exception as e:
        logger.warning(f"[answer cache] could not keep the answer: {e}")
        return False


def clear_project(project_id: str) -> int:
    """Forget every saved answer of a project (number removed)."""
    try:
        r = _redis()
        keys = list(r.scan_iter(f"{PREFIX}{project_id}:*", count=500))
        return r.delete(*keys) if keys else 0
    except Exception:
        return 0
