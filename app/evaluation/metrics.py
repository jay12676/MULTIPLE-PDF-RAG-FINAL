"""
Scoring rules for the quality check. Pure functions: no database, no model calls.

Search (free to run):
  rank          position (1-based) of the first retrieved passage from the right document
                AND the right page; None when it is not among the passages the answer gets
  hit@k         share of questions whose right page is in the top k
  MRR           mean of 1/rank (0 when missed): rewards finding it high up, not just at all
  right_doc     share of questions where at least the right document was retrieved
  facts_found   share of the expected key facts that appear anywhere in the retrieved text:
                the answer can only be right if the evidence contains it

Answers (uses the AI, about 4 requests a question):
  correct       share of the expected key facts that the answer states
  cited_right   one of the answer's citations points to the right page
  grounded      the answer check (app/reasoning/answer_check.py) found it backed by the PDFs
  refused_right for a question the PDFs do not answer: the app said so instead of inventing
"""
import re
import unicodedata
from statistics import mean
from typing import Iterable, List, Optional, Sequence

_WORD = re.compile(r"[0-9a-z]+(?:[.,][0-9]+)*")
_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are", "was", "were",
         "be", "by", "with", "as", "at", "that", "this", "it", "its", "from"}


def tokens(text: str) -> List[str]:
    """Lower-case words and numbers; "4,000" and "4000" both become "4000"."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = re.sub(r"(\w)-\s+([a-z])", r"\1\2", text)                 # "con- troversy"
    out = []
    for w in _WORD.findall(text):
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", w):
            w = w.replace(",", "")
        out.append(w)
    return out


def fact_in(fact: str, text: str) -> bool:
    """
    True when the text states the fact: every meaningful word and every number of the fact
    appears in the text. Numbers must match exactly; word order and filler words do not matter.
    """
    fact_toks = [t for t in tokens(fact) if t not in _STOP] or tokens(fact)
    if not fact_toks:
        return False
    have = set(tokens(text))
    return all(t in have for t in fact_toks)


def facts_share(facts: Sequence[str], text: str) -> Optional[float]:
    facts = [f for f in facts or [] if f and f.strip()]
    if not facts:
        return None
    return sum(fact_in(f, text) for f in facts) / len(facts)


def first_hit_rank(retrieved: Iterable[dict], doc_ids: set, pages: Sequence[int],
                   page_slack: int = 0) -> Optional[int]:
    """1-based rank of the first retrieved passage from one of `doc_ids` on one of `pages`."""
    pages = set(pages or [])
    for rank, r in enumerate(retrieved, start=1):
        if r.get("doc_id") not in doc_ids:
            continue
        page = r.get("page_number")
        if not pages or any(abs((page or 0) - p) <= page_slack for p in pages):
            return rank
    return None


def summarise(results: List[dict]) -> dict:
    """Totals over all questions of one run (each metric only over the questions it applies to)."""
    def avg(values):
        values = [v for v in values if v is not None]
        return round(mean(values), 3) if values else None

    answerable = [r for r in results if r.get("type") != "not_in_docs"]
    refusals   = [r for r in results if r.get("type") == "not_in_docs"]
    ranks = [r.get("rank") for r in answerable]
    summary = {
        "questions":   len(results),
        "answerable":  len(answerable),
        "hit@1":       avg([1.0 if k == 1 else 0.0 for k in ranks]),
        "hit@3":       avg([1.0 if k and k <= 3 else 0.0 for k in ranks]),
        "hit@6":       avg([1.0 if k else 0.0 for k in ranks]),
        "mrr":         avg([1.0 / k if k else 0.0 for k in ranks]),
        "right_doc":   avg([1.0 if r.get("right_doc") else 0.0 for r in answerable]),
        "facts_found": avg([r.get("facts_found") for r in answerable]),
        "search_ms":   avg([r.get("search_ms") for r in results]),
    }
    tried = [r for r in results if "answer" in r or "answer_error" in r]
    if tried:
        failed = [r for r in tried if "answer_error" in r]
        summary["answers_failed"] = len(failed)
        summary["answers_failed_reason"] = failed[0]["answer_error"] if failed else ""
    if any("answer" in r for r in results):
        # only answers that actually ran are scored; ones that could not run are counted above
        answered = [r for r in answerable if "answer" in r]
        summary.update({
            "correct":       avg([r.get("correct") for r in answered]),
            "cited_right":   avg([1.0 if r.get("cited_right") else 0.0 for r in answered]),
            "grounded":      avg([1.0 if r.get("grounded") else 0.0 for r in answered]),
            "confidence":    avg([r.get("confidence") for r in answered]),
            "refused_right": avg([1.0 if r.get("refused_right") else 0.0 for r in refusals if "answer" in r]),
            "answer_ms":     avg([r.get("answer_ms") for r in results if "answer" in r]),
        })
    return summary


# The headline numbers shown first, with plain-language names
HEADLINE = [
    ("hit@6",         "Search finds the right page"),
    ("hit@1",         "...as the very first result"),
    ("mrr",           "Ranking quality (MRR)"),
    ("facts_found",   "Key facts present in the evidence"),
    ("correct",       "Answers state the key facts"),
    ("cited_right",   "Answers cite the right page"),
    ("grounded",      "Answers backed by the PDFs"),
    ("refused_right", "Says \"not in your PDFs\" when it isn't"),
]


def compare(current: dict, previous: Optional[dict]) -> dict:
    """Change of each headline number since the previous run (+ better, - worse)."""
    if not previous:
        return {}
    out = {}
    for key, _ in HEADLINE:
        a, b = current.get(key), previous.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            out[key] = round(a - b, 3)
    return out
