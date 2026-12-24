import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Set

from app.reasoning.state import QAState
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import reranker
from app.retrieval.chunk_filter import is_low_value_text
from app.retrieval.context_assembler import assemble_context, RetrievedChunk
from app.retrieval.scope import resolve_scope
from app.ingestion.chunker import search_text

logger = logging.getLogger(__name__)

# "page 20", "p. 5", "slide 12", "pages 3 and 4", "pages 3-5": the user names where to look.
_PAGE_REF = re.compile(
    r"\b(?:pages?|pp?\.|pg\.?|slides?)\s*(\d{1,4})"
    r"(?:\s*(-|–|to|and|&|,)\s*(\d{1,4}))?",
    re.IGNORECASE,
)
MAX_ASKED_PAGES = 5      # "pages 1-300" is not a page question
PAGE_SLOTS      = 4      # of the 6 evidence slots, at most this many go to the named pages


# Words that ask about a page without naming a topic: "What is on page 1?", "Explain slide 10".
# Whatever else a question says is a topic, and then the normal search keeps its place.
_PAGE_ONLY_WORDS = {
    "what", "whats", "what's", "is", "are", "was", "on", "in", "of", "at", "the", "a", "an", "this",
    "that", "there", "does", "do", "say", "says", "said", "show", "shows", "shown", "explain",
    "describe", "summarize", "summarise", "summary", "tell", "me", "us", "about", "give", "please",
    "can", "could", "you", "written", "content", "contents", "it", "mean", "means", "chart", "charts",
    "figure", "figures", "diagram", "diagrams", "table", "tables", "picture", "image", "and", "to",
    "page", "pages", "slide", "slides", "p", "pp", "pg", "happens", "covered", "covers", "discussed",
}


def is_page_only(question: str) -> bool:
    """True when the question asks what is on a page or slide and names no other topic."""
    rest = _PAGE_REF.sub(" ", question or "")
    words = re.findall(r"[a-z']+", rest.lower())
    return bool(pages_in_question(question)) and all(w in _PAGE_ONLY_WORDS for w in words)


def asks_for_slide(question: str) -> bool:
    return bool(re.search(r"\bslides?\s*\d", question or "", re.IGNORECASE))


def pages_in_question(question: str) -> List[int]:
    """The page (or slide) numbers a question names, in order; [] when it names none."""
    pages: List[int] = []
    for m in _PAGE_REF.finditer(question or ""):
        first, sep, second = int(m.group(1)), (m.group(2) or "").lower(), m.group(3)
        if second is None:
            span = [first]
        elif sep in ("-", "–", "to") and first <= int(second):
            span = list(range(first, int(second) + 1))     # "pages 3-5"
        else:
            span = [first, int(second)]                     # "pages 3 and 7"
        for n in span:
            if n > 0 and n not in pages:
                pages.append(n)
    return pages if len(pages) <= MAX_ASKED_PAGES else []


def target_pages(pages: List[int], stored_numbers: Optional[str], slide: bool = False) -> Set[int]:
    """
    The PDF pages a question about these page numbers means, in one document: the PDF pages
    with that printed number (Pearl's "page 20" is PDF page 42; LPCMCI's "slide 10" is PDF
    pages 21-24) and, unless it asks for a slide the document numbers itself, that PDF page too.
    """
    from app.ingestion.page_numbers import pdf_pages_for
    printed = {p for n in pages for p in pdf_pages_for(stored_numbers, n)}
    own = set() if (slide and printed) else set(pages)
    return own | printed


def _next_page_chunks(project_id: str, found: List[RetrievedChunk],
                      allowed: Optional[Set[str]]) -> List[RetrievedChunk]:
    """The passages of the PDF page right after each found one (in the same document)."""
    from app.storage.db import SessionLocal
    from app.storage import models
    wanted = {(c.doc_id, c.page_number + 1) for c in found}
    if not wanted:
        return []
    db = SessionLocal()
    try:
        rows = (db.query(models.Chunk.chunk_id, models.Chunk.doc_id, models.Chunk.page_number)
                .filter(models.Chunk.project_id == project_id,
                        models.Chunk.doc_id.in_({d for d, _ in wanted}),
                        models.Chunk.page_number.in_({p for _, p in wanted}),
                        models.Chunk.level == 3).all())
    finally:
        db.close()
    ids = [cid for cid, doc_id, page in sorted(rows, key=lambda r: r[2])
           if (doc_id, page) in wanted and (allowed is None or cid in allowed)]
    return assemble_context([(cid, 0.0) for cid in ids])


def _page_chunks(project_id: str, pages: List[int], allowed: Optional[Set[str]],
                 slide: bool = False) -> List[RetrievedChunk]:
    """Every passage (text, table, figure) on the named pages, inside the chosen PDFs."""
    from app.storage.db import SessionLocal
    from app.storage import models
    db = SessionLocal()
    try:
        targets = {doc_id: target_pages(pages, stored, slide)
                   for doc_id, stored in db.query(models.Document.doc_id, models.Document.page_numbers)
                   .filter(models.Document.project_id == project_id).all()}
        wanted = set().union(*targets.values()) if targets else set()
        ids = [cid for cid, doc_id, page in db.query(models.Chunk.chunk_id, models.Chunk.doc_id,
                                                      models.Chunk.page_number)
               .filter(models.Chunk.project_id == project_id,
                       models.Chunk.page_number.in_(wanted),
                       models.Chunk.level == 3).all()
               if page in targets.get(doc_id, ())]
    finally:
        db.close()
    if allowed is not None:
        ids = [cid for cid in ids if cid in allowed]
    return assemble_context([(cid, 0.0) for cid in ids])


def _text_key(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _dedupe_by_text(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """
    Keep the first (best-ranked) chunk of each distinct text.

    The same PDF uploaded twice has identical chunks in both copies; without this they
    would take two evidence slots and be cited twice for one passage.
    """
    seen: Set[str] = set()
    unique = []
    for chunk in chunks:
        key = _text_key(chunk.text)
        if key in seen:
            continue
        seen.add(key)
        unique.append(chunk)
    return unique


def _retrieve_for_subq(
    project_id: str, sub_q: str, allowed_ids: Optional[Set[str]] = None
) -> List[RetrievedChunk]:
    """
    Full retrieval pipeline for a single sub-question.

    hybrid_search()    → top-100 by FAISS + BM25 + RRF  (only inside `allowed_ids` if given)
    assemble_context() → fetch chunk text from SQLite (top-25)
    reranker.rerank()  → cross-encoder scores → keeps top-10
    """
    hits = hybrid_search(project_id, sub_q, top_k=100, allowed_ids=allowed_ids)
    candidates = _dedupe_by_text(assemble_context(hits[:40]))
    # Drop bibliography / table-of-contents chunks so they don't take evidence
    # slots or show up as junk citations. Keep them only if nothing else matched.
    useful = [c for c in candidates if not is_low_value_text(c.text, c.section)]
    candidates = (useful if len(useful) >= 3 else candidates)[:25]
    pairs = [(c.chunk_id, search_text(c.text, c.section)) for c in candidates]
    reranked = reranker.rerank(sub_q, pairs, top_k=10)
    score_map = {cid: score for cid, score in reranked}
    result = []
    for chunk in candidates:
        if chunk.chunk_id in score_map:
            chunk.score = score_map[chunk.chunk_id]
            result.append(chunk)
    return result


def retriever_node(state: QAState) -> QAState:
    """
    Node 2 — Runs hybrid search for every sub-question in parallel,
    deduplicates results, reranks, and returns top-6 chunks.

    Sub-questions are dispatched concurrently so a 3-sub-question
    query takes ~1× retrieval time instead of 3×.
    """
    project_id    = state["project_id"]
    sub_questions = state["sub_questions"]

    # Documents the user ticked in the chat (None = ask about everything)
    scope = resolve_scope(project_id, state.get("doc_ids"))
    allowed = scope.chunk_ids if scope is not None else None

    seen: Dict[str, RetrievedChunk] = {}

    with ThreadPoolExecutor(max_workers=min(4, len(sub_questions))) as executor:
        futures = {
            executor.submit(_retrieve_for_subq, project_id, sub_q, allowed): sub_q
            for sub_q in sub_questions
        }
        for future in as_completed(futures):
            try:
                for chunk in future.result():
                    if chunk.chunk_id not in seen or seen[chunk.chunk_id].score < chunk.score:
                        seen[chunk.chunk_id] = chunk
            except Exception as e:
                logger.warning(f"Sub-question retrieval failed: {e}")

    ranked = sorted(seen.values(), key=lambda c: c.score, reverse=True)
    final_chunks = _dedupe_by_text(ranked)[:6]

    # The question names a page or slide ("what does the chart on page 20 show?"): search finds
    # passages by meaning, and "page 20" means nothing to it, so put that page's own passages
    # (best first) in front, and keep the best of the normal search behind them.
    question = state.get("standalone_query") or state.get("user_query") or ""
    pages = pages_in_question(question)
    if pages:
        try:
            on_page = _dedupe_by_text(_page_chunks(project_id, pages, allowed,
                                                   slide=asks_for_slide(question)))
            if on_page:
                scores = dict(reranker.rerank(
                    question, [(c.chunk_id, search_text(c.text, c.section)) for c in on_page],
                    top_k=len(on_page)))
                for c in on_page:
                    c.score = scores.get(c.chunk_id, c.score)
                on_page.sort(key=lambda c: c.score, reverse=True)
                if is_page_only(question):
                    # "What is on page 1?" has no topic, so the normal search only finds noise
                    # (figure captions that say "page"): use the page itself, then the next page,
                    # where its text often continues.
                    picked = on_page[:6]
                    if len(picked) < 6:
                        nxt = _next_page_chunks(project_id, picked, allowed)
                        picked = _dedupe_by_text(picked + nxt)
                    final_chunks = picked[:6]
                else:
                    picked = on_page[:PAGE_SLOTS]
                    rest = [c for c in _dedupe_by_text(ranked)
                            if c.chunk_id not in {p.chunk_id for p in picked}]
                    final_chunks = _dedupe_by_text(picked + rest)[:6]
        except Exception as e:                    # never lose the normal answer over this
            logger.warning(f"Page lookup failed: {e}")

    logger.info(
        f"Retrieved {len(final_chunks)} unique chunks "
        f"from {len(sub_questions)} sub-questions"
        + (f" (only inside: {', '.join(scope.names)})" if scope is not None else "")
    )

    return {
        **state,
        "retrieved_chunks": final_chunks,
        "scope_names": scope.names if scope is not None else [],
        "scope_groups": scope.groups if scope is not None else [],
    }
