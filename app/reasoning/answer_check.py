"""
How sure are we that the answer is correct according to the PDFs?

The old confidence only measured how well the found passages matched the WORDS of the
question, so a vague question ("difference in both the PPT?") scored 5% even when the
answer was right. This checks the answer itself, without any extra model request:

  1. Backed statements  - each statement in the answer is compared with the passages it
                          cites (the words must largely appear there, and every number it
                          gives must appear there). A statement without a citation must be
                          backed by the retrieved passages as a whole.
  2. Chosen PDFs used   - when the user picked several documents, did the answer draw on
                          each of them? (Identical copies count as one document.)
  3. Search match       - how well the passages matched the question (the old score),
                          kept with a small weight.

confidence = 0.6 x backed + 0.2 x chosen-PDFs-used + 0.2 x search match
           (no choice made: 0.75 x backed + 0.25 x search match)
"""
import logging
import re
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_CITE = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[a-z][a-z0-9\-]+")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")

_STOP = {
    "the", "and", "for", "are", "was", "were", "with", "that", "this", "these", "those",
    "from", "into", "onto", "its", "their", "there", "them", "they", "than", "then",
    "has", "have", "had", "not", "but", "also", "which", "who", "whom", "whose", "what",
    "when", "where", "how", "why", "can", "could", "will", "would", "should", "may",
    "might", "been", "being", "both", "each", "other", "such", "only", "very", "more",
    "most", "some", "any", "all", "one", "two", "via", "per", "about", "over", "under",
    "between", "while", "whereas", "does", "did", "doing", "done", "use", "uses", "used",
    "using", "like", "e.g", "i.e", "etc", "our", "your", "you", "his", "her", "him",
    "she", "itself", "same", "different", "deck", "presentation", "document", "pdf",
    "slide", "slides", "shows", "show", "describes", "describe", "presents", "present",
    "focuses", "focus", "covers", "cover", "discusses", "discussed", "reports", "report",
    "explains", "explain", "mentions", "mentioned", "states", "stated", "says", "notes",
    "details", "lists", "gives", "provides", "provide", "includes", "include",
    "concentrates", "emphasizes", "short", "answer", "direct", "key", "points",
}

# Some models write citations as 【2】 or 【2†L4-L9】 instead of [2].
_ODD_CITE = re.compile(r"【\s*(\d{1,2}(?:\s*[,，]\s*\d{1,2})*)[^】\n]{0,40}】")

# Questions that are about how several documents relate; only these need every chosen PDF.
_COMPARISON = re.compile(
    r"\b(differ\w*|difference|compar\w*|contrast\w*|versus|vs\.?|both|between|each|all\s+(?:the\s+)?"
    r"(?:pdfs|documents|files|papers|decks|ppts?)|similar\w*|in\s+common|agree|disagree)\b",
    re.I,
)

# The model was told to open with "The documents do not cover this." when the evidence
# does not answer the question; also accept the usual ways of saying the same.
_SAYS_MISSING = re.compile(
    r"^\W*(?:(?:the\s+)?(?:provided\s+|available\s+|given\s+)?"
    r"(?:documents?|evidence|pdfs?|sources?|passages?|files?)\s+(?:do|does)\s*(?:not|n't)\s+"
    r"(?:cover|contain|answer|mention|discuss|address|include|provide|say)"
    r"|i\s+(?:could\s*(?:not|n't)|cannot|can't|did\s*(?:not|n't))\s+find"
    r"|there\s+is\s+no\s+(?:information|mention|evidence))",
    re.I,
)
NOT_FOUND_SHARE = 1 / 3     # fewer than this share of statements backed -> "not in your PDFs"
NOT_FOUND_CAP = 0.2         # the confidence of an answer the PDFs do not give

MIN_WORDS = 4          # shorter pieces ("Key differences", "Aspect") are labels, not claims
CITED_OVERLAP = 0.5    # share of a statement's words that must appear in its cited passages
UNCITED_OVERLAP = 0.6  # stricter when the statement names no source
RERANK_BACKED = 0.0    # cross-encoder score above which a passage clearly backs a statement


# ── text helpers ────────────────────────────────────────────────────────────

def normalize_citations(text: str) -> str:
    """Rewrite 【2】 / 【2, 3】 / 【2†L4-L9】 as [2] / [2, 3] so they are recognised everywhere."""
    return _ODD_CITE.sub(lambda m: "[" + re.sub(r"\s*[,，]\s*", ", ", m.group(1)) + "]", text or "")


def says_not_found(answer: str) -> bool:
    """Does the answer itself open by saying the documents do not cover the question?"""
    first = _clean((answer or "").strip().split("\n", 1)[0])
    return bool(_SAYS_MISSING.search(first))


def support_verdict(answer: str, claims: int, backed: int) -> str:
    """'not_found' when the PDFs do not give this answer, otherwise 'supported'."""
    if says_not_found(answer):
        return "not_found"
    if claims == 0:
        return "supported" if _cited(answer or "") else "not_found"
    return "not_found" if backed / claims < NOT_FOUND_SHARE else "supported"


def is_comparison(question: str) -> bool:
    return bool(_COMPARISON.search(question or ""))


def _clean(text: str) -> str:
    text = _CITE.sub(" ", text)
    text = re.sub(r"[*_`#>]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _words(text: str) -> List[str]:
    return [w.strip("-") for w in _WORD.findall(text.lower()) if w.strip("-") not in _STOP and len(w) > 2]


def _numbers(text: str) -> set:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def _cited(text: str) -> List[int]:
    found = []
    for group in _CITE.findall(text):
        found += [int(n) for n in group.split(",")]
    return found


def split_claims(answer: str) -> List[Tuple[str, List[int]]]:
    """
    The answer as checkable statements: [(text without markup, [cited numbers])].
    Sentences, list items and table rows each count as one statement; headings and
    table headers are skipped.
    """
    claims: List[Tuple[str, List[int]]] = []
    lines = (answer or "").split("\n")
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("|"):
            if _TABLE_SEP.match(line):
                continue
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if _TABLE_SEP.match(nxt):
                continue                                    # header row
            cells = [c.strip() for c in line.strip("|").split("|")]
            text = " ".join(cells[1:]) if len(cells) > 2 else " ".join(cells)
            if len(_words(_clean(text))) >= MIN_WORDS:
                claims.append((_clean(text), _cited(line)))
            continue
        line = re.sub(r"^(#{1,6}\s+|[-*•]\s+|\d{1,3}[.)]\s+)", "", line)
        for sentence in _SENTENCE_END.split(line):
            text = _clean(sentence)
            if re.fullmatch(r"[^:]{0,40}:", text):
                continue                                    # "Key points:" label
            if len(_words(text)) >= MIN_WORDS:
                claims.append((text, _cited(sentence)))
    return claims


def _overlap(claim_words: List[str], passage: str) -> float:
    if not claim_words:
        return 0.0
    pw = set(_words(passage))
    stems = {w[:5] for w in pw}
    hits = sum(1 for w in claim_words if w in pw or w[:5] in stems)
    return hits / len(claim_words)


def _numbers_found(claim: str, passage: str) -> bool:
    need = _numbers(claim)
    if not need:
        return True
    have = _numbers(passage)
    return all(n in have for n in need)


def _rerank_scores(claim: str, passages: Sequence[str]) -> List[float]:
    try:
        from app.retrieval.reranker import reranker
        return [float(s) for s in reranker._model.rerank(claim, list(passages))]
    except Exception as e:                       # the check must never break an answer
        logger.warning(f"[answer_check] reranker unavailable: {e}")
        return [float("-inf")] * len(passages)


def is_backed(claim: str, cited: List[int], chunks: Sequence) -> bool:
    """Is this one statement supported by the passages (the ones it cites, if any)?"""
    words = _words(claim)
    cited_texts = [chunks[n - 1].text for n in dict.fromkeys(cited) if 1 <= n <= len(chunks)]
    if cited_texts:
        passages, needed = cited_texts, CITED_OVERLAP
    else:
        passages, needed = [c.text for c in chunks], UNCITED_OVERLAP
    if not passages:
        return False
    together = "\n".join(passages)
    if not _numbers_found(claim, together):
        return False                             # a number the PDFs never state
    if _overlap(words, together) >= needed:
        return True
    # Worded differently from the passage: let the cross-encoder judge the meaning.
    return max(_rerank_scores(claim, passages)) > RERANK_BACKED


# ── the score ───────────────────────────────────────────────────────────────

def assess_answer(
    answer: str,
    chunks: Sequence,
    search_match: float,
    chosen_groups: Optional[List[List[str]]] = None,
    question: str = "",
) -> Tuple[float, Dict]:
    """
    Returns (confidence 0.05-0.99, details for the UI).

    chosen_groups: the documents the user picked, identical copies grouped together
                   (None or fewer than 2 groups: no choice to check).
    question:      the user's question. Only a comparison ("difference", "both", "compare"...)
                   has to draw on every chosen document; "What is X?" may use just one.
    """
    claims = split_claims(answer)
    backed = sum(1 for text, cited in claims if is_backed(text, cited, chunks))
    backed_share = backed / len(claims) if claims else 0.0

    cited_docs = {
        chunks[n - 1].doc_id
        for _, cited in claims for n in cited if 1 <= n <= len(chunks)
    }
    detail: Dict = {
        "claims":       len(claims),
        "backed":       backed,
        "search_match": round(search_match, 2),
    }

    if chosen_groups and len(chosen_groups) >= 2 and is_comparison(question):
        used = sum(1 for group in chosen_groups if cited_docs & set(group))
        detail["docs_chosen"] = len(chosen_groups)
        detail["docs_used"] = used
        score = 0.6 * backed_share + 0.2 * (used / len(chosen_groups)) + 0.2 * search_match
    else:
        score = 0.75 * backed_share + 0.25 * search_match

    detail["verdict"] = support_verdict(answer, len(claims), backed)
    if detail["verdict"] == "not_found":
        score = min(score, NOT_FOUND_CAP)

    confidence = round(max(0.05, min(0.99, score)), 2)
    logger.info(f"[answer_check] {backed}/{len(claims)} backed, detail={detail} -> {confidence}")
    return confidence, detail
