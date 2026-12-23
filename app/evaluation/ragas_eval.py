"""
RAGAS check: the industry-standard scores for a RAG app. Internal only (not in the UI).

    python -m app.evaluation.ragas_eval --project default_project            (5 questions)
    python -m app.evaluation.ragas_eval --project default_project --limit 3

It takes answerable questions from the project's test questions (app/evaluation/golden_set),
asks each one through the real chat pipeline, and lets RAGAS mark the result with an AI judge:

    faithfulness       does every claim in the answer come from the passages it was given?
    answer_relevancy   does the answer address the question that was asked?
    context_precision  are the passages found useful, with the useful ones ranked first?
    context_recall     do the passages contain everything the reference answer needs?

Cost: about 4 requests of the main model a question (the answer being judged) and about
12 of the judge model (settings.RAGAS_JUDGE_MODEL). Groq counts limits per model, so the
judging does not use up the main model's daily requests.

Reports are kept in data/eval/<project_id>/ragas/ (the newest 20). A score that drops by
10 points or more since the previous run is reported by app/evaluation/alerts.
"""
import argparse
import glob
import json
import logging
import math
import os
import re
import uuid
from collections import OrderedDict
from datetime import datetime
from typing import Callable, Dict, List, Optional

from app.config import settings
from app.evaluation.alerts import find_drops, raise_alerts
from app.evaluation.golden_set import load_set, project_dir
from app.reasoning.ai_errors import ai_failure_message, is_daily_limit

logger = logging.getLogger(__name__)

METRICS = [
    ("faithfulness",      "Faithfulness (answer sticks to the PDFs)"),
    ("answer_relevancy",  "Answer relevancy (answers the question asked)"),
    ("context_precision", "Context precision (useful passages ranked first)"),
    ("context_recall",    "Context recall (passages hold all that is needed)"),
]
# RAGAS column name -> our name
_COLUMNS = {
    "faithfulness":                          "faithfulness",
    "answer_relevancy":                      "answer_relevancy",
    "llm_context_precision_with_reference":  "context_precision",
    "context_recall":                        "context_recall",
}
CONTEXT_CHARS = 2000        # each passage as the judge sees it (the chat model saw the same)
JUDGE_RETRIES = 8           # per judge request, waiting as long as Groq asks each time
RELEVANCY_GUESSES = 3       # questions the judge writes back from each answer (averaged)

_CITATION = re.compile(r"\[\d+(?:\s*[,\u2013-]\s*\d+)*\]")
_MARKUP = re.compile(r"\*\*|__|`|^#+\s*|[\u201c\u201d\u2018\u2019\"]", re.MULTILINE)


def clean_answer(text: str) -> str:
    """
    The answer as plain sentences for the judge: no citation markers ([1], [2-3]), no bold,
    headings or quote marks. Measured on a correct answer: answer relevancy 0.38 -> 0.50,
    while an off-topic answer stayed at 0.06 (so wrong answers are still caught).
    """
    text = _MARKUP.sub("", _CITATION.sub("", text or ""))
    return re.sub(r"[ \t]+", " ", re.sub(r"\s+([.,;:!?])", r"\1", text)).strip()
KEEP_REPORTS = 20


# ── Reports ──────────────────────────────────────────────────────────────────

def ragas_dir(project_id: str) -> str:
    return os.path.join(project_dir(project_id), "ragas")


def list_ragas_reports(project_id: str) -> List[str]:
    return sorted(glob.glob(os.path.join(ragas_dir(project_id), "*.json")))


def latest_ragas_reports(project_id: str, n: int = 1) -> List[dict]:
    """The newest `n` RAGAS reports, newest first."""
    out = []
    for path in reversed(list_ragas_reports(project_id)[-n:]):
        with open(path, encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def last_complete_report(project_id: str) -> Optional[dict]:
    """The newest report in which every question was answered and every score worked out."""
    for path in reversed(list_ragas_reports(project_id)):
        with open(path, encoding="utf-8") as f:
            report = json.load(f)
        if report.get("complete", True):
            return report
    return None


def _save(project_id: str, report: dict) -> str:
    folder = ragas_dir(project_id)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, datetime.utcnow().strftime("%Y%m%dT%H%M%S%f") + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    for old in list_ragas_reports(project_id)[:-KEEP_REPORTS]:
        try:
            os.remove(old)
        except OSError:
            pass
    return path


# ── Picking questions ────────────────────────────────────────────────────────

def pick_questions(golden: dict, limit: int) -> List[dict]:
    """
    Answerable questions that have a reference answer, taken in turn from each document
    (so 5 questions cover 5 documents rather than the first document 5 times).
    """
    by_doc: "OrderedDict[str, List[dict]]" = OrderedDict()
    for q in golden.get("questions") or []:
        if q.get("type", "fact") == "not_in_docs" or not (q.get("answer") or "").strip():
            continue
        by_doc.setdefault(q.get("doc") or "", []).append(q)
    picked: List[dict] = []
    while len(picked) < limit and any(by_doc.values()):
        for queue in by_doc.values():
            if queue and len(picked) < limit:
                picked.append(queue.pop(0))
    return picked


# ── One answer, with the passages the model read ─────────────────────────────

def _text(chunk) -> str:
    return (getattr(chunk, "text", None) or (chunk.get("text") if isinstance(chunk, dict) else "") or "")


def answer_with_contexts(project_id: str, question: str) -> dict:
    """The chat pipeline's answer and exactly the passages it was given (nothing is saved)."""
    from app.reasoning.qa_graph import qa_chain
    state = qa_chain.invoke({
        "user_query": question, "project_id": project_id, "session_id": f"ragas-{uuid.uuid4()}",
        "conversation_history": [], "doc_ids": [], "scope_names": [], "scope_groups": [],
        "standalone_query": question, "sub_questions": [], "retrieved_chunks": [],
        "aggregated_evidence": "", "iterations": 0, "final_answer": "", "citations": [],
        "confidence": 0.0, "confidence_detail": {}, "follow_up_questions": [],
    })
    contexts = [_text(c)[:CONTEXT_CHARS] for c in state.get("retrieved_chunks") or []]
    return {"answer": state.get("final_answer") or "", "contexts": [c for c in contexts if c.strip()]}


# ── Scoring with RAGAS ───────────────────────────────────────────────────────

def _judge_llm():
    from langchain_groq import ChatGroq
    from ragas.llms import LangchainLLMWrapper
    extra = {"reasoning_effort": "low"} if "gpt-oss" in settings.RAGAS_JUDGE_MODEL else {}
    # The judge allows ~8000 tokens a minute and one RAGAS score can ask ~4000. The Groq
    # client waits as long as the service says ("try again in 5.8s") and tries again, which
    # RAGAS's own retry does not do for these calls.
    # bypass_n: GROQ answers one reply per request ("'n' must be at most 1"), so RAGAS sends
    # the answer-relevancy guesses as separate requests instead of asking for several at once.
    return LangchainLLMWrapper(ChatGroq(
        model=settings.RAGAS_JUDGE_MODEL, api_key=settings.GROQ_API_KEY,
        temperature=0, max_tokens=2048, max_retries=JUDGE_RETRIES, **extra), bypass_n=True)


def _local_embeddings():
    """The app's own embedding model (runs locally: no AI requests)."""
    from langchain_core.embeddings import Embeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from app.ingestion.embedder import embedder

    class _Local(Embeddings):
        def embed_documents(self, texts):
            return embedder.embed_texts(list(texts)).tolist()

        def embed_query(self, text):
            return embedder.embed_texts([text])[0].tolist()

    return LangchainEmbeddingsWrapper(_Local())


def score_samples(samples: List[dict]) -> List[Dict[str, Optional[float]]]:
    """
    RAGAS scores for each sample ({question, answer, contexts, reference}), in order.
    A score RAGAS could not work out (e.g. the judge hit its limit) is None.
    """
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
    from ragas.metrics import (Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall,
                               ResponseRelevancy)
    dataset = EvaluationDataset([
        SingleTurnSample(user_input=s["question"], response=clean_answer(s["answer"]),
                         retrieved_contexts=s["contexts"], reference=s["reference"])
        for s in samples])
    result = evaluate(
        dataset,
        # Answer relevancy: the judge writes RELEVANCY_GUESSES questions back from the answer
        # and they are compared with the real one (averaged, so the score is steadier).
        metrics=[Faithfulness(), ResponseRelevancy(strictness=RELEVANCY_GUESSES),
                 LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=_judge_llm(), embeddings=_local_embeddings(),
        # One request at a time with patient retries: the judge allows ~8000 tokens a minute.
        run_config=RunConfig(max_workers=1, max_retries=6, max_wait=60, timeout=240),
        show_progress=False, raise_exceptions=False,
    )
    rows = result.to_pandas().to_dict("records")
    out = []
    for row in rows:
        scores = {}
        for column, key in _COLUMNS.items():
            value = row.get(column)
            scores[key] = None if value is None or (isinstance(value, float) and math.isnan(value)) \
                else round(float(value), 3)
        out.append(scores)
    return out


# ── The run ──────────────────────────────────────────────────────────────────

def _mean(values: List[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 3) if vals else None


def run_ragas(project_id: str, limit: Optional[int] = None,
              progress: Optional[Callable[[int, int], None]] = None,
              answer: Callable = answer_with_contexts, scorer: Callable = score_samples) -> dict:
    """Answer the questions, score them with RAGAS, save and return the report."""
    golden = load_set(project_id)
    if not golden or not golden.get("questions"):
        raise ValueError("This project has no test questions yet. Create them first.")
    items = pick_questions(golden, limit or settings.RAGAS_QUESTIONS)
    if not items:
        raise ValueError("No test question has a reference answer to compare with.")

    rows, samples, stopped = [], [], ""
    for n, item in enumerate(items, start=1):
        row = {"id": item.get("id"), "question": item["question"], "doc": item.get("doc", ""),
               "reference": item["answer"]}
        if stopped:
            row["skipped"] = stopped
        else:
            try:
                out = answer(project_id, item["question"])
                row["answer"], row["contexts"] = out["answer"], len(out["contexts"])
                if not out["answer"].strip() or not out["contexts"]:
                    row["skipped"] = "no answer or no passages to judge"
                else:
                    samples.append({"question": item["question"], "answer": out["answer"],
                                    "contexts": out["contexts"], "reference": item["answer"]})
                    row["_sample"] = len(samples) - 1
            except Exception as e:
                reason = ai_failure_message(e) or f"error: {str(e)[:150]}"
                row["skipped"] = reason
                logger.warning(f"[ragas] answer could not run for {item.get('id')}: {str(e)[:200]}")
                if is_daily_limit(str(e)) or "daily request limit" in reason:
                    stopped = "skipped: the main model's daily limit was reached"
        rows.append(row)
        if progress:
            progress(n, len(items) + 1)

    scores = scorer(samples) if samples else []
    for row in rows:
        i = row.pop("_sample", None)
        if i is not None:
            row["scores"] = scores[i] if i < len(scores) else {k: None for k, _ in METRICS}
    if progress:
        progress(len(items) + 1, len(items) + 1)

    summary = {key: _mean([(r.get("scores") or {}).get(key) for r in rows]) for key, _ in METRICS}
    judged = [r for r in rows if r.get("scores")]
    summary.update({
        "questions": len(rows),
        "scored": sum(1 for r in judged if any(v is not None for v in r["scores"].values())),
        "skipped": sum(1 for r in rows if r.get("skipped")),
        "unscored_values": sum(1 for r in judged for v in r["scores"].values() if v is None),
    })
    # Only a complete run is compared, and only with the last complete run: a run cut short
    # by an AI limit (a few questions or scores missing) would show a "drop" that is not real.
    complete = (summary["scored"] == summary["questions"] > 0
                and not summary["skipped"] and not summary["unscored_values"])
    previous = last_complete_report(project_id) if complete else None
    prev_summary = previous["summary"] if previous else None
    change = {}
    if prev_summary:
        for key, _ in METRICS:
            a, b = summary.get(key), prev_summary.get(key)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                change[key] = round(a - b, 3)
    report = {
        "project_id": project_id,
        "created_at": datetime.utcnow().isoformat(timespec="seconds"),
        "judge_model": settings.RAGAS_JUDGE_MODEL,
        "answer_model": settings.GROQ_MODEL,
        "summary": summary,
        "change": change,
        "complete": complete,
        "previous_at": previous["created_at"] if previous else None,
        "alerts": find_drops(change, METRICS, summary),
        "results": rows,
    }
    _save(project_id, report)
    raise_alerts(project_id, "RAGAS", report["alerts"])
    return report


def format_report(report: dict) -> str:
    """The report as plain text (for the command line and the logs)."""
    s, change = report["summary"], report.get("change") or {}
    lines = [f"RAGAS check of '{report['project_id']}' ({report['created_at']} UTC), "
             f"judge {report['judge_model']}: {s['scored']} of {s['questions']} questions scored"]
    for key, label in METRICS:
        value = s.get(key)
        shown = f"{value:.2f}" if isinstance(value, (int, float)) else "could not be scored"
        delta = f"  ({change[key]:+.2f} since last run)" if change.get(key) else ""
        lines.append(f"  {label:<52} {shown}{delta}")
    if s.get("skipped"):
        reasons = sorted({r["skipped"] for r in report["results"] if r.get("skipped")})
        lines.append(f"  {s['skipped']} question(s) skipped: {'; '.join(reasons)}")
    if s.get("unscored_values"):
        lines.append(f"  {s['unscored_values']} score(s) could not be worked out "
                     f"(often the judge's per-minute or daily limit); they are left out")
    if not report.get("complete", True):
        lines.append("  Incomplete run: not compared with earlier runs, and no alerts raised. "
                     "Run it again once the AI limits have refilled.")
    for alert in report.get("alerts") or []:
        lines.append(f"  ⚠ {alert}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="DocuMind RAGAS check (internal)")
    ap.add_argument("--project", default="default_project")
    ap.add_argument("--limit", type=int, default=None,
                    help=f"questions to score (default {settings.RAGAS_QUESTIONS})")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    for noisy in ("httpx", "ragas", "langchain"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    print(format_report(run_ragas(args.project, limit=args.limit,
                                  progress=lambda d, t: print(f"  ... {d}/{t}", flush=True))))


if __name__ == "__main__":
    main()
