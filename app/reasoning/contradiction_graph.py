"""
Contradiction Detection Pipeline
================================
Scans the indexed documents of a project for claims that genuinely conflict.

Flow:
  load_chunks -> compare_pairs -> save_contradictions -> END

Strategy (built to avoid false positives):
  1. Seed passages: up to CANDIDATE_SEEDS substantive level-3 paragraphs sampled evenly
     across the smaller document of each pair (bibliography / table-of-contents skipped).
  2. For each seed, find the most similar passage in the other document
     (vector search restricted to that document, then cross-encoder rerank).
     This makes sure both sides talk about the SAME subject.
  2b. Shortlist: this matching runs on the local models only (no AI-service cost), so many
     passages can be looked at. Only the SEEDS_PER_PAIR best-matched pairs go on to the AI
     judge: the places where both documents most clearly discuss the same thing, with a
     small preference for passages that both state numbers (where conflicts usually are).
  3. A strict judge decides whether the two passages make incompatible claims
     that are each the document's own position (not history, background,
     criticised views or examples).
  4. The quoted sentences must appear verbatim in the source passages.
  5. A second, skeptical review must confirm before anything is saved. The reviewer
     sees the full passages (a qualifier such as "in adults over 65" can decide it) and
     answers up to three times; two matching answers win, because a single answer from
     the model is not always the same twice.

Reliability (so a busy AI service can never look like "no contradictions"):
  * A short rate limit is waited out and retried; a daily limit stops the scan at once.
  * Every comparison that could not run is counted, and the scan reports how many.
  * A scan that is incomplete never deletes results that were already saved.
"""
import json
import logging
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import combinations
from typing import TypedDict, List, Optional

import groq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

from app.config import settings
from app.reasoning.llm import make_llm
from app.retrieval.chunk_filter import is_low_value_text
from app.storage.db import SessionLocal
from app.storage import models

logger = logging.getLogger(__name__)

_llm = make_llm(
    temperature=0,
    max_tokens=1024,
    max_retries=0,        # retries are handled in _ask(), where limits are understood
    on_busy=False,        # _ask() waits out per-minute limits; only a daily limit or outage switches
)

SEEDS_PER_PAIR   = 8      # passages per document pair sent to the AI judge (bounds LLM cost)
CANDIDATE_SEEDS  = 40     # passages per document matched locally to choose those 8
NUMBER_BONUS     = 0.5    # added to the match score when both passages state numbers
SHORTLIST_WORKERS = 4
MIN_SEED_WORDS   = 40     # ignore thin passages (slides have short pages)
CANDIDATES       = 6      # counterpart candidates reranked per seed
MIN_RELEVANCE    = 0.5    # cross-encoder logit the best counterpart must exceed
MIN_CONFIDENCE   = 0.7    # judge's own confidence, only used AFTER all checks pass
PASSAGE_CHARS    = 1800
MAX_WORKERS      = 4
ASK_ATTEMPTS     = 4      # tries per model call for brief outages and unreadable answers
MAX_RETRY_WAIT   = 30     # seconds; a single wait longer than this means "the service is saturated"
MAX_TOTAL_WAIT   = 100    # seconds of rate-limit waiting one call may spend (a per-minute cap clears within a minute)
REVIEW_VOTES     = 3      # the reviewer answers up to 3 times; the first two matching answers win


# ── State ────────────────────────────────────────────────────────────────────

class ContradictionState(TypedDict):
    project_id:     str
    doc_chunks:     dict        # {doc_id: {"filename": str, "seeds": [dict]}}
    contradictions: List[dict]
    scan:           dict        # {"checks_total", "checks_failed", "reason"} filled by compare_pairs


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


class AIBusy(Exception):
    """The model service refused the request because of a rate limit."""

    def __init__(self, message: str, daily: bool = False):
        super().__init__(message)
        self.daily = daily          # True: waiting will not help (a per-day cap)


class UnreadableAnswer(Exception):
    """The model answered, but not with the JSON we asked for (twice in a row)."""


_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def _retry_after_seconds(message: str) -> Optional[float]:
    """Seconds from "...Please try again in 14m24s." / "in 6s" / "in 350ms"; None if absent."""
    m = re.search(r"try again in\s+([0-9hms.\s]+)", message or "", re.IGNORECASE)
    if not m:
        return None
    parts = _DURATION.findall(m.group(1).lower())
    if not parts:
        return None
    return sum(float(num) * _UNIT_SECONDS[unit] for num, unit in parts)


def _is_daily_limit(message: str) -> bool:
    return bool(re.search(r"per day|\(RPD\)|\(TPD\)", message or "", re.IGNORECASE))


def _is_rate_limit(err: Exception) -> bool:
    text = str(err).lower()
    return isinstance(err, groq.RateLimitError) or "rate_limit" in text or "429" in text


def _is_transient(err: Exception) -> bool:
    return isinstance(err, (groq.APIConnectionError, groq.APITimeoutError, groq.InternalServerError))


def _ask(system: str, prompt: str) -> dict:
    """
    One model call that returns parsed JSON, or raises.

    * Per-minute rate limit  -> wait the time the service asks for, retrying until MAX_TOTAL_WAIT is used up.
    * Per-day rate limit     -> raise AIBusy(daily=True) straight away; waiting is pointless.
    * Brief outage / timeout -> short back-off and retry.
    * Reply that is not JSON -> ask once more, then raise UnreadableAnswer.
    A failure is never turned into an empty answer: the caller must know the check did not run.
    """
    unreadable = failures = 0
    waited = 0.0
    while True:
        try:
            resp = _llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
        except Exception as e:
            if _is_rate_limit(e):
                msg = str(e)
                if _is_daily_limit(msg):
                    raise AIBusy(msg, daily=True) from e
                requested = _retry_after_seconds(msg)
                wait = (requested if requested is not None else 2.0 ** min(failures + 1, 5)) + random.uniform(0, 1)
                # Several threads share one per-minute allowance, so waiting is not a failure:
                # keep going until the time budget is spent, not after a fixed number of tries.
                if (requested is not None and requested > MAX_RETRY_WAIT) or waited + wait > MAX_TOTAL_WAIT:
                    raise AIBusy(msg, daily=False) from e
                failures += 1
                waited += wait
                time.sleep(wait)
                continue
            failures += 1
            if _is_transient(e) and failures < ASK_ATTEMPTS:
                time.sleep(2.0 ** failures)
                continue
            raise
        parsed = _parse_json(resp.content)
        if parsed is not None:
            return parsed
        unreadable += 1
        if unreadable >= 2:
            raise UnreadableAnswer("the model did not return valid JSON")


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
            .order_by(models.Document.upload_date)
            .all()
        )
        doc_chunks: dict = {}
        seen_files: set = set()
        for doc in docs:
            # An identical copy of a document cannot contradict it; comparing them would only
            # spend model calls (and a limited daily quota) on nothing.
            if doc.content_hash:
                if doc.content_hash in seen_files:
                    continue
                seen_files.add(doc.content_hash)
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
                for r in _sample_evenly(good, CANDIDATE_SEEDS)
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


def _doc_chunk_ids(doc_id: str) -> set:
    """The level-3 chunk ids of one document (the search is restricted to these)."""
    db = SessionLocal()
    try:
        return {cid for (cid,) in db.query(models.Chunk.chunk_id)
                .filter(models.Chunk.doc_id == doc_id, models.Chunk.level == 3)}
    finally:
        db.close()


def _best_counterpart(project_id: str, seed_text: str, other_doc_id: str,
                      allowed_ids: Optional[set] = None) -> Optional[dict]:
    """Most similar usable passage to `seed_text` inside `other_doc_id`."""
    # Imported lazily: loads the ONNX models only when this feature actually runs
    from app.ingestion.embedder import embedder
    from app.retrieval.reranker import reranker
    from app.storage.vector_store import vector_store

    query = " ".join(seed_text.split()[:200])
    if allowed_ids is None:
        allowed_ids = _doc_chunk_ids(other_doc_id)
    # Searching inside the other document only: in a project-wide search a large book
    # could fill every one of the top results, leaving a small document with no match.
    hits = vector_store.search(project_id, embedder.embed_query(query), top_k=CANDIDATES * 4,
                               allowed_ids=allowed_ids)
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
        return {"chunk_id": best.chunk_id, "text": best.text, "page": best.page_number, "score": score}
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

The passages those sentences come from, for context:

Passage A:
{a}

Passage B:
{b}

Be skeptical. Answer "yes" ONLY if both statements are each document's own position on the
SAME question and they are genuinely incompatible. Read the surrounding passage: a qualifier
(a different group, condition, time period or method) can mean they do not conflict.
Answer "no" if one is history, background, a criticised view, a different scope or method,
or the two are merely about different things.

Return ONLY JSON: {{"verdict": "yes" | "no"}}"""


def _review(fa: str, fb: str, qa: str, qb: str, why: str, a: str, b: str) -> bool:
    """
    The skeptical second opinion, decided by vote.

    The model does not always answer the same way twice (the same pair got yes / no / yes at
    temperature 0), so one answer could randomly discard a real contradiction. It is asked up
    to REVIEW_VOTES times and the first two matching answers decide, which costs only one
    extra call when the first two agree. A rate limit or bad answer propagates: the check
    did not run, and the caller counts it as such.
    """
    prompt = _REVIEW_PROMPT.format(fa=fa, fb=fb, qa=qa, qb=qb, why=why, a=a, b=b)
    yes = no = 0
    for _ in range(REVIEW_VOTES):
        verdict = str(_ask(_JUDGE_SYSTEM, prompt).get("verdict", "")).strip().lower()
        if verdict == "yes":
            yes += 1
        else:
            no += 1
        if yes >= 2:
            return True
        if no >= 2:
            return False
    return yes > no


def _check_pair(project_id: str, seed_doc: dict, other_doc: dict,
                seed: dict, other_id: str, stop: Optional[threading.Event] = None) -> dict:
    """
    Compare one seed passage with its best counterpart.

    Returns {"found": dict | None, "failed": bool, "reason": str}. `failed` means the
    comparison could NOT be completed (service busy, error); it is different from
    "compared and no contradiction", which is found=None, failed=False.
    """
    if stop is not None and stop.is_set():
        return {"found": None, "failed": True, "reason": "skipped"}
    try:
        # The shortlist has usually matched it already; otherwise match it now.
        match = seed["match"] if "match" in seed else _best_counterpart(project_id, seed["text"], other_id)
        if not match:
            return {"found": None, "failed": False, "reason": ""}

        a, b = seed["text"][:PASSAGE_CHARS], match["text"][:PASSAGE_CHARS]
        verdict = _ask(_JUDGE_SYSTEM, _JUDGE_PROMPT.format(
            fa=seed_doc["filename"], fb=other_doc["filename"], a=a, b=b))
        if verdict.get("contradiction") is not True:
            return {"found": None, "failed": False, "reason": ""}

        qa, qb = verdict.get("quote_a", ""), verdict.get("quote_b", "")
        if not (_quote_in(qa, seed["text"]) and _quote_in(qb, match["text"])):
            logger.info("[contradictions] dropped: quote not found verbatim in source")
            return {"found": None, "failed": False, "reason": ""}
        if float(verdict.get("confidence", 0)) < MIN_CONFIDENCE:
            return {"found": None, "failed": False, "reason": ""}

        if not _review(seed_doc["filename"], other_doc["filename"], qa, qb,
                       verdict.get("explanation", ""), a, b):
            logger.info(f"[contradictions] dropped by reviewer: {verdict.get('topic')}")
            return {"found": None, "failed": False, "reason": ""}

        return {"found": {
            "topic":       verdict.get("topic", "General"),
            "text_a":      f"{qa} [p. {seed['page']}]",
            "text_b":      f"{qb} [p. {match['page']}]",
            "explanation": verdict.get("explanation", ""),
            "confidence":  float(verdict.get("confidence", MIN_CONFIDENCE)),
        }, "failed": False, "reason": ""}
    except AIBusy as e:
        if stop is not None:
            stop.set()                      # the service is saturated: do not hammer it further
        logger.warning(f"[contradictions] AI service busy ({'daily limit' if e.daily else 'rate limit'}): {str(e)[:160]}")
        return {"found": None, "failed": True, "reason": "rate_limit_daily" if e.daily else "rate_limit"}
    except Exception as e:
        logger.warning(f"[contradictions] pair check failed: {e}")
        return {"found": None, "failed": True, "reason": "error"}


_HAS_NUMBER = re.compile(r"\d")


def _shortlist(project_id: str, seeds: List[dict], other_id: str) -> dict:
    """
    Choose which seed passages are worth an AI check.

    Every seed is matched with its closest passage in the other document using the local
    models only (no AI-service calls). Seeds with no real counterpart are dropped; the rest
    are ranked by how closely the two passages match, with a small bonus when both state
    numbers. Two seeds that land on the same counterpart would be the same comparison twice,
    so only the better one is kept. The best SEEDS_PER_PAIR are returned, each with its match.

    Returns {"seeds": [...], "failed": n, "looked_at": n}. `failed` counts passages that could
    not be matched because of an error, so the scan can report itself as incomplete.
    """
    if len(seeds) <= SEEDS_PER_PAIR:
        return {"seeds": seeds, "failed": 0, "looked_at": len(seeds)}

    allowed = _doc_chunk_ids(other_id)

    def match(seed):
        try:
            return seed, _best_counterpart(project_id, seed["text"], other_id, allowed), False
        except Exception as e:
            logger.warning(f"[contradictions] could not match a passage: {e}")
            return seed, None, True

    with ThreadPoolExecutor(max_workers=SHORTLIST_WORKERS) as pool:
        results = list(pool.map(match, seeds))

    best_per_counterpart: dict = {}
    failed = 0
    for seed, m, err in results:
        if err:
            failed += 1
            continue
        if not m:
            continue
        rank = m["score"]
        if _HAS_NUMBER.search(seed["text"]) and _HAS_NUMBER.search(m["text"]):
            rank += NUMBER_BONUS
        key = m.get("chunk_id") or m["text"]
        if key not in best_per_counterpart or rank > best_per_counterpart[key][0]:
            best_per_counterpart[key] = (rank, {**seed, "match": m})

    ranked = sorted(best_per_counterpart.values(), key=lambda x: x[0], reverse=True)
    chosen = [s for _, s in ranked[:SEEDS_PER_PAIR]]
    logger.info(f"[contradictions] matched {len(seeds)} passages locally, "
                f"{len(ranked)} have a real counterpart, checking the best {len(chosen)}")
    return {"seeds": chosen, "failed": failed, "looked_at": len(seeds)}


def _summarise_reason(reasons: set) -> str:
    """The most useful single reason for an incomplete scan ('' when complete)."""
    for r in ("rate_limit_daily", "rate_limit", "error"):
        if r in reasons:
            return r
    return ""


def compare_pairs(state: ContradictionState) -> ContradictionState:
    """For every document pair, compare topic-matched passages and keep verified conflicts."""
    project_id = state["project_id"]
    docs = state["doc_chunks"]
    found: List[dict] = []
    total = failed = 0
    reasons: set = set()
    stop = threading.Event()        # set when the AI service says "no more": skip the rest

    for id_x, id_y in combinations(list(docs.keys()), 2):
        # Seed from the smaller document: its claims are the ones to look up in the larger one
        seed_id, other_id = (
            (id_x, id_y) if docs[id_x]["n_chunks"] <= docs[id_y]["n_chunks"] else (id_y, id_x)
        )
        seed_doc, other_doc = docs[seed_id], docs[other_id]

        picked = _shortlist(project_id, seed_doc["seeds"], other_id)
        if picked["failed"]:
            total += picked["failed"]
            failed += picked["failed"]
            reasons.add("error")

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            results = list(pool.map(
                lambda sd: _check_pair(project_id, seed_doc, other_doc, sd, other_id, stop),
                picked["seeds"],
            ))

        seen_topics = set()
        for res in results:
            total += 1
            if res["failed"]:
                failed += 1
                reasons.add(res["reason"])
            r = res["found"]
            if not r:
                continue
            key = _norm(r["topic"])
            if key in seen_topics:
                continue
            seen_topics.add(key)
            r["doc_id_1"], r["doc_id_2"] = seed_id, other_id
            found.append(r)

    scan = {"checks_total": total, "checks_failed": failed, "reason": _summarise_reason(reasons)}
    if failed:
        logger.warning(f"[contradictions] scan INCOMPLETE: {failed} of {total} comparison(s) could not run "
                       f"({scan['reason'] or 'unknown'}); {len(found)} contradiction(s) found among the rest")
    else:
        logger.info(f"[contradictions] verified {len(found)} contradiction(s) from {total} comparison(s)")
    return {**state, "contradictions": found, "scan": scan}


_PAGE_TAG = re.compile(r"\s*\[p\.\s*\d+\]\s*$")


def _quote_key(text: str) -> str:
    """A stored quote without its trailing "[p. 3]" tag, normalised for comparison."""
    return _norm(_PAGE_TAG.sub("", text or ""))


def _same_finding(x: dict, y: dict) -> bool:
    """
    True when two results describe the same contradiction.

    The model words the topic differently on every run ("hip fracture risk" / "vitamin D hip
    fracture risk"), so labels alone cannot tell. The same two documents quoting the same
    sentence on either side is the same finding; an identical topic label also counts.
    """
    if {x["doc_id_1"], x["doc_id_2"]} != {y["doc_id_1"], y["doc_id_2"]}:
        return False
    if _norm(x["topic"]) == _norm(y["topic"]):
        return True
    def sides(r):
        return {r["doc_id_1"]: _quote_key(r["text_1"]), r["doc_id_2"]: _quote_key(r["text_2"])}
    sx, sy = sides(x), sides(y)
    return any(sx[d] and sx[d] == sy[d] for d in sx)


def save_contradictions(state: ContradictionState) -> ContradictionState:
    """
    Persist the scan.

    A COMPLETE scan replaces the previous results. An INCOMPLETE one (some comparisons could not
    run) never deletes anything: it only adds what it newly found, so a busy AI service cannot
    wipe results that were already good. The scan summary is stored too, so the app can say so.
    """
    scan = state.get("scan") or {"checks_total": 0, "checks_failed": 0, "reason": ""}
    complete = scan["checks_failed"] == 0
    project_id = state["project_id"]

    db = SessionLocal()
    try:
        query = db.query(models.Contradiction).filter_by(project_id=project_id)
        if complete:
            query.delete()
            kept: List[dict] = []
        else:
            kept = [
                {"doc_id_1": r.doc_id_1, "doc_id_2": r.doc_id_2, "topic": r.topic,
                 "text_1": r.text_1, "text_2": r.text_2}
                for r in query.all()
            ]

        for item in state["contradictions"]:
            new = {"doc_id_1": item.get("doc_id_1"), "doc_id_2": item.get("doc_id_2"),
                   "topic": item.get("topic", "General"),
                   "text_1": item.get("text_a", ""), "text_2": item.get("text_b", "")}
            if any(_same_finding(new, old) for old in kept):
                continue
            kept.append(new)
            db.add(models.Contradiction(
                project_id  = project_id,
                topic       = new["topic"],
                doc_id_1    = new["doc_id_1"],
                text_1      = new["text_1"],
                doc_id_2    = new["doc_id_2"],
                text_2      = new["text_2"],
                explanation = item.get("explanation", ""),
                confidence  = item.get("confidence", 0.5),
            ))
        db.flush()

        db.merge(models.ContradictionScan(
            project_id    = project_id,
            scanned_at    = datetime.utcnow(),
            checks_total  = scan["checks_total"],
            checks_failed = scan["checks_failed"],
            reason        = scan["reason"],
            found         = db.query(models.Contradiction).filter_by(project_id=project_id).count(),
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
