import logging


from app.config import settings
from app.reasoning.llm import make_llm
from app.reasoning.state import QAState

logger = logging.getLogger(__name__)

_llm = make_llm(
    temperature=0,
)

_SYSTEM = """You are a precise document analysis assistant who explains things clearly to a reader who has NOT read the documents.
- Answer ONLY from the provided evidence — do not use outside knowledge.
- Cite every factual claim using [number] notation matching the evidence list.
- If the evidence does not answer the question at all, begin your answer with exactly "The documents do not cover this." and then briefly say what related information they do contain (with citations). Never fill the gap with outside knowledge.
- If the evidence answers only part of the question, answer that part and clearly state what is missing.
- Evidence headers may say "Page 23 (printed number 1)": 23 is the page's position in the PDF file, 1 is the number printed on the page (a book's page number or a slide number). "Slide N" means the slide with printed number N. "Page N" can mean the PDF page N or the page with printed number N: answer about the one the evidence covers, and if the evidence has both and they differ, say which is which (for example "page 1 of the book is PDF page 23"). Never answer that a page is not covered when evidence with that printed number is there.

How to write the answer:
- Start with a direct answer in one or two plain sentences.
- Then explain in short bullets or short paragraphs. Use simple words, short sentences, no long blocks of text.
- The first time you use a technical term or abbreviation, say what it means in a few plain words.
- When you give a number, say what it measures (for example "F1 score 0.71, a balance of precision and recall").
- For a comparison question ("difference", "compare", "vs"): first say in one sentence how the documents relate (same topic or different). Then give 2-3 short bullets per document. Then a "Key differences" table: a blank line before it, a header row, a separator row (|---|---|---|), one row per line, 3-5 rows, columns "Aspect" and the document names, and at most one short phrase (under 15 words) per cell. Finish with a line starting "In short:" that sums it up.
- Do not repeat the same fact in several places."""


def build_messages(state: QAState) -> list:
    """System prompt + last 3 turns of history + the evidence/question message."""
    # Last 3 turns of conversation (6 messages: 3 user + 3 assistant)
    history = state.get("conversation_history", [])[-6:]

    # If a follow-up was rewritten for searching, tell the model how it was understood
    # (the evidence below was retrieved for that version).
    understood = state.get("standalone_query") or state["user_query"]
    question = f"Question: {state['user_query']}\n"
    if understood.strip() != state["user_query"].strip():
        question += f"(Understood as: {understood})\n"

    # When the user picked documents, say so: "both files" / "the PPTs" mean these.
    chosen = state.get("scope_names") or []
    scope_line = (
        f"The user chose to ask only about: {', '.join(chosen)}. "
        f"Phrases like \"both documents\" or \"the files\" refer to these.\n\n"
        if chosen else ""
    )

    messages = [{"role": "system", "content": _SYSTEM}]
    messages += history
    messages.append({
        "role": "user",
        "content": (
            f"Evidence from documents:\n\n"
            f"{state['aggregated_evidence']}\n\n"
            f"---\n\n"
            f"{scope_line}"
            f"{question}\n"
            f"Answer using ONLY the evidence above. Cite sources with [number]."
        ),
    })
    return messages


def compute_confidence(chunks) -> float:
    """
    Confidence from top-3 reranker scores.
    ms-marco cross-encoder outputs raw logits in range roughly [-10, +10].
    We linearly normalise to [0.05, 0.99] so low-relevance docs show low
    confidence and high-relevance docs show high confidence.
    """
    if not chunks:
        return 0.05
    top_scores = sorted([c.score for c in chunks], reverse=True)[:3]
    avg_logit  = sum(top_scores) / len(top_scores)
    clamped    = max(-10.0, min(10.0, avg_logit))
    return round(0.05 + (clamped + 10.0) / 20.0 * 0.94, 2)


def stream_answer(state: QAState):
    """
    Streams the answer from the LLM as it is written.

    Yields ("thinking", None) when the model starts its private reasoning
    (not part of the answer) and ("token", text) for each piece of the real answer.
    """
    thinking_sent = False
    for chunk in _llm.stream(build_messages(state)):
        text = chunk.content
        if text:
            yield "token", text
        elif not thinking_sent and chunk.additional_kwargs.get("reasoning_content"):
            thinking_sent = True
            yield "thinking", None


def reasoning_node(state: QAState) -> QAState:
    """
    Node 4 — GROQ LLM reads the aggregated evidence and writes the answer.

    Includes the last 3 conversation turns so follow-up questions
    like "What about the second one?" have context.
    (The streaming endpoint calls stream_answer() directly instead.)
    """
    response = _llm.invoke(build_messages(state))

    return {
        **state,
        "final_answer": response.content,
        "confidence":   compute_confidence(state["retrieved_chunks"]),
        "iterations":   state.get("iterations", 0) + 1,
    }
