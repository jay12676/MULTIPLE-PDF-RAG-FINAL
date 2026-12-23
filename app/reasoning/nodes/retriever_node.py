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
