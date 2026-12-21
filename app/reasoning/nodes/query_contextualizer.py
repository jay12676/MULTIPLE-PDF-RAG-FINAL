"""
Turns a follow-up question into a standalone one before searching.

Retrieval looks only at the words of the question it is given, so a follow-up such
as "Can you say that more simply?" or "What about the second one?" matches nothing in
the documents even though the chat history makes the meaning obvious. When the
question looks like it depends on the conversation, one short LLM call rewrites it
using the recent history ("Explain what a collider is in simpler terms.").

Ordinary self-contained questions skip the call entirely, so they cost no extra time.
The user's original wording is never changed in the chat or the saved history; the
rewrite is used only for searching (and shown to the model as how the question was understood).
"""
import logging
import re
from typing import List, Optional

from langchain_groq import ChatGroq

from app.config import settings

logger = logging.getLogger(__name__)

_llm = ChatGroq(
    model=settings.GROQ_MODEL,
    api_key=settings.GROQ_API_KEY,
    temperature=0,
    # This model "thinks" before it answers and the thinking counts toward the limit, so a
    # small cap cuts the question off mid-word ("What is the LPC"). Leave plenty of room.
    max_tokens=1000,
)

HISTORY_MESSAGES = 4          # the last two turns are enough to resolve "it" / "that"
HISTORY_CHARS    = 500        # an answer's opening carries its topic; no need for all of it
MAX_REWRITE_CHARS = 300       # a "question" longer than this is the model rambling, not a rewrite
VERY_SHORT_WORDS = 2          # "Why?", "Example?", "More please" can only mean something in context

# Words that point back at something said earlier
_REFERENCES = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|he|him|his|she|her|one|ones|"
    r"former|latter|above|previous|previously|earlier|before|same|such)\b",
    re.IGNORECASE,
)
# Openers and phrases that only make sense as a continuation
_CONTINUATIONS = re.compile(
    r"^\s*(and|but|so|also|then|why|what about|how about|more|again|another|next|"
    r"elaborate|simplify|expand|continue|go on)\b"
    r"|\b(more (?:simply|detail|clearly|briefly)|simpler|in more detail|in detail|"
    r"an example|examples|rephrase|repeat|shorter|shorten|tell me more)\b",
    re.IGNORECASE,
)

_PROMPT = """Rewrite the user's latest message as one standalone question that can be understood \
without seeing the conversation.

Rules:
- Resolve pronouns and references ("it", "that", "the second one", "say that more simply") using the conversation.
- Keep the user's intent. Do not answer the question. Do not add topics the user did not ask about.
- If the latest message is already a complete, standalone question, return it unchanged.
- Return ONLY the rewritten question on a single line, with no quotes and no explanation.

Conversation:
{history}

Latest message: {query}

Standalone question:"""


def needs_context(query: str, history: List[dict]) -> bool:
    """True when the question probably depends on earlier messages (and there are some)."""
    if not history:
        return False
    query = (query or "").strip()
    if not query:
        return False
    if len(query.split()) <= VERY_SHORT_WORDS:
        return True
    return bool(_REFERENCES.search(query) or _CONTINUATIONS.search(query))


def format_history(history: List[dict]) -> str:
    lines = []
    for msg in history[-HISTORY_MESSAGES:]:
        who = "User" if msg.get("role") == "user" else "Assistant"
        text = re.sub(r"\s+", " ", str(msg.get("content", ""))).strip()
        if len(text) > HISTORY_CHARS:
            text = text[:HISTORY_CHARS].rsplit(" ", 1)[0] + "…"
        lines.append(f"{who}: {text}")
    return "\n".join(lines)


def clean_rewrite(raw: str, original: str = "") -> Optional[str]:
    """The rewritten question, or None when the model's reply should not be trusted."""
    if not raw:
        return None
    text = raw.strip().strip("`").strip()
    text = text.splitlines()[0].strip() if text else ""
    text = re.sub(r"^(standalone question|rewritten question|question)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = text.strip().strip("\"'“”‘’").strip()
    if not text or len(text) > MAX_REWRITE_CHARS:
        return None
    if re.match(r"^(i'?m sorry|i cannot|i can'?t|sorry|as an ai)", text, re.IGNORECASE):
        return None
    return text


def contextualize_query(query: str, history: List[dict]) -> str:
    """The standalone version of `query`, or `query` itself if no rewrite is needed or possible."""
    if not needs_context(query, history):
        return query
    try:
        prompt = _PROMPT.format(history=format_history(history), query=query.strip())
        response = _llm.invoke(prompt)
        if (getattr(response, "response_metadata", None) or {}).get("finish_reason") == "length":
            # ran out of tokens mid-sentence: a cut-off question would search for the wrong thing
            logger.warning("Follow-up rewrite was cut off — searching with the original question")
            return query
        rewritten = clean_rewrite(response.content, query)
    except Exception as e:
        logger.warning(f"Follow-up rewrite failed: {e} — searching with the original question")
        return query
    if not rewritten:
        return query
    if rewritten != query:
        logger.info(f"Follow-up rewritten for search: {query!r} -> {rewritten!r}")
    return rewritten
