"""
Contradiction Detection Pipeline
================================
Scans the indexed documents of a project for claims that genuinely conflict.

Flow:
  load_chunks -> compare_pairs -> save_contradictions -> END

Strategy (built to avoid false positives):
  1. Seed passages: substantive level-3 paragraphs sampled evenly across the
     smaller document of each pair (bibliography / table-of-contents skipped).
  2. For each seed, find the most similar passage in the other document
     (vector search restricted to that document, then cross-encoder rerank).
     This makes sure both sides talk about the SAME subject.
  3. A strict judge decides whether the two passages make incompatible claims
     that are each the document's own position (not history, background,
     criticised views or examples).
  4. The quoted sentences must appear verbatim in the source passages.
  5. A second, skeptical review must confirm before anything is saved.
"""
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from typing import TypedDict, List, Optional

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

from app.config import settings
from app.retrieval.chunk_filter import is_low_value_text
from app.storage.db import SessionLocal
from app.storage import models

logger = logging.getLogger(__name__)

_llm = ChatGroq(
    model=settings.GROQ_MODEL,
    api_key=settings.GROQ_API_KEY,
    temperature=0,
    max_tokens=1024,
)

SEEDS_PER_PAIR   = 8      # passages compared per document pair (bounds LLM cost)
MIN_SEED_WORDS   = 40     # ignore thin passages (slides have short pages)
CANDIDATES       = 6      # counterpart candidates reranked per seed
MIN_RELEVANCE    = 0.5    # cross-encoder logit the best counterpart must exceed
MIN_CONFIDENCE   = 0.7    # judge's own confidence, only used AFTER all checks pass
PASSAGE_CHARS    = 1800
MAX_WORKERS      = 4


# ── State ────────────────────────────────────────────────────────────────────

class ContradictionState(TypedDict):
    project_id:     str
    doc_chunks:     dict        # {doc_id: {"filename": str, "seeds": [dict]}}
    contradictions: List[dict]


# ── Helpers ──────────────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _quote_in(quote: str, passage: str) -> bool:
    """True if the quote really comes from the passage (tolerates PDF hyphenation)."""
    q, p = _norm(quote), _norm(passage)
    if not q:
        return False
    if q in p:
        return True
    q_tokens = q.split()
    p_tokens = set(p.split())
    if len(q_tokens) < 5:
        return False
    return sum(t in p_tokens for t in q_tokens) / len(q_tokens) >= 0.9


def _parse_json(raw: str) -> Optional[dict]:
    raw = (raw or "").strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(raw[start:end + 1])
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _ask(system: str, prompt: str) -> Optional[dict]:
    resp = _llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
    return _parse_json(resp.content)


def _sample_evenly(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


# ── Nodes ────────────────────────────────────────────────────────────────────

def load_chunks(state: ContradictionState) -> ContradictionState:
    """Pick substantive seed passages, spread across each indexed document."""
    db = SessionLocal()
    try:
        docs = (
            db.query(models.Document)
            .filter_by(project_id=state["project_id"], status="indexed")
            .all()
        )
        doc_chunks: dict = {}
        for doc in docs:
            rows = (
                db.query(models.Chunk)
                .filter_by(doc_id=doc.doc_id, level=3)
                .order_by(models.Chunk.page_number)
                .all()
            )
            good = [
                r for r in rows
                if (r.word_count or 0) >= MIN_SEED_WORDS
                and not is_low_value_text(r.text, r.section)
            ]
            seeds = [
                {"chunk_id": r.chunk_id, "text": r.text, "page": r.page_number}
                for r in _sample_evenly(good, SEEDS_PER_PAIR)
            ]
            if seeds:
                doc_chunks[doc.doc_id] = {
                    "filename": doc.filename,
                    "seeds":    seeds,
                    "n_chunks": len(rows),
                }
        return {**state, "doc_chunks": doc_chunks}
    finally:
        db.close()


def _best_counterpart(project_id: str, seed_text: str, other_doc_id: str) -> Optional[dict]:
    """Most similar usable passage to `seed_text` inside `other_doc_id`."""
    # Imported lazily: loads the ONNX models only when this feature actually runs
    from app.ingestion.embedder import embedder
    from app.retrieval.reranker import reranker
    from app.storage.vector_store import vector_store

    query = " ".join(seed_text.split()[:200])
    hits = vector_store.search(project_id, embedder.embed_query(query), top_k=400)
    if not hits:
        return None
    order = {cid: i for i, (cid, _) in enumerate(hits)}

    db = SessionLocal()
    try:
        rows = (
            db.query(models.Chunk)
            .filter(
                models.Chunk.chunk_id.in_(list(order)),
                models.Chunk.doc_id == other_doc_id,
                models.Chunk.level == 3,
            )
            .all()
        )
        rows = [r for r in rows if not is_low_value_text(r.text, r.section)]
        rows.sort(key=lambda r: order[r.chunk_id])
        rows = rows[:CANDIDATES]
        if not rows:
            return None

        ranked = reranker.rerank(
            query, [(r.chunk_id, r.text) for r in rows], top_k=1
        )
        best_id, score = ranked[0]
        if score <= MIN_RELEVANCE:
            return None
        best = next(r for r in rows if r.chunk_id == best_id)
        return {"text": best.text, "page": best.page_number, "score": score}
    finally:
        db.close()


_JUDGE_SYSTEM = "You are a rigorous fact-checker. Return only valid JSON."

_JUDGE_PROMPT = """Compare two passages: A (from "{fa}") and B (from "{fb}").

Report a CONTRADICTION only if ALL of these hold:
1. Both passages address the same specific question or quantity.
2. Each claim is the document's OWN position or finding. It is NOT history or background,
   a view the author is criticising, a hypothetical, an example, or a citation of others.
3. The two claims cannot both be true.
Different scope, method, emphasis or level of detail is NOT a contradiction.
Ignore bibliographies, tables of contents and front matter.
When in doubt, answer false.

Passage A:
{a}

Passage B:
{b}

Return ONLY JSON.
If there is no contradiction: {{"contradiction": false}}
Otherwise: {{"contradiction": true, "topic": "<short label>",
"quote_a": "<one verbatim sentence from A>", "quote_b": "<one verbatim sentence from B>",
"explanation": "<one sentence on why they cannot both be true>", "confidence": <0-1>}}"""

_REVIEW_PROMPT = """A reviewer flagged this as a contradiction between two documents.

Document A ({fa}) says: "{qa}"
Document B ({fb}) says: "{qb}"
Claimed reason: {why}

Be skeptical. Answer "yes" ONLY if both statements are each document's own position on the
SAME question and they are genuinely incompatible. Answer "no" if one is history, background,
a criticised view, a different scope or method, or the two are merely about different things.

Return ONLY JSON: {{"verdict": "yes" | "no"}}"""


def _check_pair(project_id: str, seed_doc: dict, other_doc: dict,
                seed: dict, other_id: str) -> Optional[dict]:
    try:
        match = _best_counterpart(project_id, seed["text"], other_id)
        if not match:
            return None

        a, b = seed["text"][:PASSAGE_CHARS], match["text"][:PASSAGE_CHARS]
        verdict = _ask(_JUDGE_SYSTEM, _JUDGE_PROMPT.format(
            fa=seed_doc["filename"], fb=other_doc["filename"], a=a, b=b))
        if not verdict or verdict.get("contradiction") is not True:
            return None

        qa, qb = verdict.get("quote_a", ""), verdict.get("quote_b", "")
        if not (_quote_in(qa, seed["text"]) and _quote_in(qb, match["text"])):
            logger.info("[contradictions] dropped: quote not found verbatim in source")
            return None
        if float(verdict.get("confidence", 0)) < MIN_CONFIDENCE:
            return None

        review = _ask(_JUDGE_SYSTEM, _REVIEW_PROMPT.format(
            fa=seed_doc["filename"], fb=other_doc["filename"],
            qa=qa, qb=qb, why=verdict.get("explanation", "")))
        if not review or str(review.get("verdict", "")).lower() != "yes":
            logger.info(f"[contradictions] dropped by reviewer: {verdict.get('topic')}")
            return None

        return {
            "topic":       verdict.get("topic", "General"),
            "text_a":      f"{qa} [p. {seed['page']}]",
            "text_b":      f"{qb} [p. {match['page']}]",
            "explanation": verdict.get("explanation", ""),
            "confidence":  float(verdict.get("confidence", MIN_CONFIDENCE)),
        }
    except Exception as e:
        logger.warning(f"[contradictions] pair check failed: {e}")
        return None


def compare_pairs(state: ContradictionState) -> ContradictionState:
    """For every document pair, compare topic-matched passages and keep verified conflicts."""
    project_id = state["project_id"]
    docs = state["doc_chunks"]
    found: List[dict] = []

    for id_x, id_y in combinations(list(docs.keys()), 2):
        # Seed from the smaller document: its claims are the ones to look up in the larger one
        seed_id, other_id = (
            (id_x, id_y) if docs[id_x]["n_chunks"] <= docs[id_y]["n_chunks"] else (id_y, id_x)
        )
        seed_doc, other_doc = docs[seed_id], docs[other_id]

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            results = list(pool.map(
                lambda s: _check_pair(project_id, seed_doc, other_doc, s, other_id),
                seed_doc["seeds"],
            ))

        seen_topics = set()
        for r in results:
            if not r:
                continue
            key = _norm(r["topic"])
            if key in seen_topics:
                continue
            seen_topics.add(key)
            r["doc_id_1"], r["doc_id_2"] = seed_id, other_id
            found.append(r)

    logger.info(f"[contradictions] verified {len(found)} contradiction(s)")
    return {**state, "contradictions": found}


def save_contradictions(state: ContradictionState) -> ContradictionState:
    """Persist verified contradictions (clearing the previous scan first)."""
    db = SessionLocal()
    try:
        db.query(models.Contradiction).filter_by(
            project_id=state["project_id"]
        ).delete()

        for item in state["contradictions"]:
            db.add(models.Contradiction(
                project_id  = state["project_id"],
                topic       = item.get("topic", "General"),
                doc_id_1    = item.get("doc_id_1"),
                text_1      = item.get("text_a", ""),
                doc_id_2    = item.get("doc_id_2"),
                text_2      = item.get("text_b", ""),
                explanation = item.get("explanation", ""),
                confidence  = item.get("confidence", 0.5),
            ))
        db.commit()
    except Exception as e:
        logger.error(f"Failed to save contradictions: {e}")
        db.rollback()
    finally:
        db.close()
    return state


# ── Graph ────────────────────────────────────────────────────────────────────

def build_contradiction_graph():
    g = StateGraph(ContradictionState)
    g.add_node("load_chunks",         load_chunks)
    g.add_node("compare_pairs",       compare_pairs)
    g.add_node("save_contradictions", save_contradictions)

    g.set_entry_point("load_chunks")
    g.add_edge("load_chunks",         "compare_pairs")
    g.add_edge("compare_pairs",       "save_contradictions")
    g.add_edge("save_contradictions", END)
    return g.compile()


contradiction_chain = build_contradiction_graph()
