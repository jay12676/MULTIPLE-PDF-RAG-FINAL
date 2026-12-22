from typing import TypedDict, List


class QAState(TypedDict):
    # ── Input ──────────────────────────────────────────────────────────
    user_query:           str
    project_id:           str
    session_id:           str
    conversation_history: List[dict]   # [{"role": "user/assistant", "content": "..."}]
    doc_ids:              List[str]    # documents the user chose to ask about ([] = all of them)

    # ── Intermediate (filled by nodes) ────────────────────────────────
    standalone_query:    str           # the question rewritten to need no chat context (== user_query if it already did)
    scope_names:         List[str]     # file names of those documents (filled by the retriever)
    scope_groups:        List[List[str]]  # those documents, identical copies grouped together
    sub_questions:       List[str]
    retrieved_chunks:    list          # List[RetrievedChunk] from context_assembler
    aggregated_evidence: str           # formatted evidence string sent to LLM
    iterations:          int           # how many reasoning loops have run (max 3)

    # ── Output ────────────────────────────────────────────────────────
    final_answer:        str
    citations:           List[dict]
    confidence:          float
    confidence_detail:   dict          # what the confidence is made of (shown under the answer)
    follow_up_questions: List[str]
