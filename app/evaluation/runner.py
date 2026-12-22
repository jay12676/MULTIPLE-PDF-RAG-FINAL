"""
Run the quality check of a project and keep the report.

    search only (free):   python -m app.evaluation.runner --project default_project
    with answers:         python -m app.evaluation.runner --project default_project --answers
    make the questions:   python -m app.evaluation.runner --project default_project --generate

The search check runs the real retrieval (hybrid search + re-ranker, exactly what a chat
question gets) and costs no AI requests. The answer check runs the whole pipeline, so it
costs about 4 AI requests a question.

Reports are kept in data/eval/<project_id>/reports/ (the newest 20), and the newest is
compared with the one before it, so a change that makes search worse shows up at once.
"""
import argparse
import glob
import json
import logging
import os
import time
import uuid
from datetime import datetime
from typing import Callable, List, Optional

from app.evaluation import metrics
from app.evaluation.golden_set import load_set, project_dir
from app.storage import models
from app.storage.db import SessionLocal

logger = logging.getLogger(__name__)

KEEP_REPORTS = 20


def _reports_dir(project_id: str) -> str:
    return os.path.join(project_dir(project_id), "reports")


def list_reports(project_id: str) -> List[str]:
    return sorted(glob.glob(os.path.join(_reports_dir(project_id), "*.json")))


def load_report(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def latest_reports(project_id: str, n: int = 2) -> List[dict]:
    """The newest `n` reports, newest first."""
    return [load_report(p) for p in reversed(list_reports(project_id)[-n:])]


def _same_document_ids(db, project_id: str, item: dict) -> set:
    """The expected document and its identical copies (a copy's page is just as right)."""
    docs = db.query(models.Document).filter_by(project_id=project_id).all()
    target = next((d for d in docs if item.get("doc_id") and d.doc_id == item["doc_id"]), None) \
        or next((d for d in docs if item.get("doc") and d.filename == item["doc"]), None)
    if target is None:
        return set()
    if not target.content_hash:
        return {target.doc_id}
    return {d.doc_id for d in docs if d.content_hash == target.content_hash}


def _search(project_id: str, question: str) -> List[dict]:
    """Exactly the passages a chat question would get (no AI: the question is used as is)."""
    from app.reasoning.nodes.retriever_node import retriever_node
    state = retriever_node({"project_id": project_id, "sub_questions": [question], "doc_ids": []})
    return [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "page_number": c.page_number,
             "filename": c.filename, "text": c.text, "score": round(float(c.score), 3)}
            for c in state["retrieved_chunks"]]


def _answer(project_id: str, question: str) -> dict:
    """The whole pipeline, as the chat runs it (without saving anything)."""
    from app.reasoning.qa_graph import qa_chain
    state = qa_chain.invoke({
        "user_query": question, "project_id": project_id, "session_id": f"eval-{uuid.uuid4()}",
        "conversation_history": [], "doc_ids": [], "scope_names": [], "scope_groups": [],
        "standalone_query": question, "sub_questions": [], "retrieved_chunks": [],
        "aggregated_evidence": "", "iterations": 0, "final_answer": "", "citations": [],
        "confidence": 0.0, "confidence_detail": {}, "follow_up_questions": [],
    })
    return {"answer": state.get("final_answer", ""), "citations": state.get("citations") or [],
            "confidence": float(state.get("confidence") or 0.0),
            "detail": state.get("confidence_detail") or {}}


def _ai_failure(err: Exception) -> str:
    """A short, plain reason why an answer could not be produced."""
    msg = str(err)
    low = msg.lower()
    if "per day" in low or "(rpd)" in low or "(tpd)" in low:
        return "AI daily limit reached"
    if "rate_limit" in low or "429" in msg:
        return "AI busy (per-minute limit)"
    return f"error: {msg[:120]}"


def run(project_id: str, with_answers: bool = False, limit: Optional[int] = None,
        progress: Optional[Callable[[int, int], None]] = None,
        search: Callable = _search, answer: Callable = _answer) -> dict:
    """Score every question of the project's golden set; save and return the report."""
    golden = load_set(project_id)
    if not golden or not golden.get("questions"):
        raise ValueError("This project has no test questions yet. Create them first.")
    items = golden["questions"][:limit] if limit else golden["questions"]

    results = []
    ai_stopped = ""                 # set when the AI said "no more today": stop asking it
    db = SessionLocal()
    try:
        for n, item in enumerate(items, start=1):
            row = {"id": item.get("id"), "question": item["question"], "type": item.get("type", "fact"),
                   "doc": item.get("doc", ""), "pages": item.get("pages", []), "facts": item.get("facts", [])}
            t0 = time.perf_counter()
            try:
                retrieved = search(project_id, item["question"])
            except Exception as e:
                logger.warning(f"[eval] search failed for {item.get('id')}: {e}")
                retrieved, row["error"] = [], f"search failed: {e}"
            row["search_ms"] = round((time.perf_counter() - t0) * 1000)

            if row["type"] != "not_in_docs":
                ids = _same_document_ids(db, project_id, item)
                row["rank"] = metrics.first_hit_rank(retrieved, ids, item.get("pages", []))
                row["right_doc"] = any(r["doc_id"] in ids for r in retrieved)
                row["facts_found"] = metrics.facts_share(item.get("facts", []),
                                                         " ".join(r["text"] for r in retrieved))
            row["retrieved"] = [{"filename": r["filename"], "page": r["page_number"], "score": r["score"]}
                                for r in retrieved]

            if with_answers:
                out = None
                if ai_stopped:
                    row["answer_error"] = ai_stopped
                else:
                    t1 = time.perf_counter()
                    try:
                        out = answer(project_id, item["question"])
                    except Exception as e:
                        # An answer that could not run is NOT a wrong answer: it is reported as
                        # such and left out of the scores (like a contradiction scan cut short).
                        row["answer_error"] = _ai_failure(e)
                        logger.warning(f"[eval] answer could not run for {item.get('id')}: {str(e)[:200]}")
                        if row["answer_error"].startswith("AI daily limit"):
                            ai_stopped = row["answer_error"]
                    row["answer_ms"] = round((time.perf_counter() - t1) * 1000)
                if out is not None:
                    row["answer"] = out["answer"]
                    row["confidence"] = round(out["confidence"], 3)
                    verdict = (out.get("detail") or {}).get("verdict", "")
                    if row["type"] == "not_in_docs":
                        row["refused_right"] = verdict == "not_found"
                    else:
                        ids = _same_document_ids(db, project_id, item)
                        row["correct"] = metrics.facts_share(item.get("facts", []), out["answer"])
                        row["cited_right"] = metrics.first_hit_rank(out["citations"], ids, item.get("pages", [])) is not None
                        row["grounded"] = bool(out["answer"]) and verdict != "not_found"
            results.append(row)
            if progress:
                progress(n, len(items))
    finally:
        db.close()

    summary = metrics.summarise(results)
    previous = latest_reports(project_id, 1)
    report = {
        "project_id": project_id,
        "created_at": datetime.utcnow().isoformat(timespec="seconds"),
        "with_answers": with_answers,
        "golden_set_created": golden.get("created_at"),
        "summary": summary,
        "change": metrics.compare(summary, previous[0]["summary"] if previous else None),
        "previous_at": previous[0]["created_at"] if previous else None,
        "results": results,
    }
    _save_report(project_id, report)
    return report


def _save_report(project_id: str, report: dict) -> str:
    folder = _reports_dir(project_id)
    os.makedirs(folder, exist_ok=True)
    name = datetime.utcnow().strftime("%Y%m%dT%H%M%S%f") + ("-answers" if report["with_answers"] else "-search")
    path = os.path.join(folder, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    for old in list_reports(project_id)[:-KEEP_REPORTS]:
        try:
            os.remove(old)
        except OSError:
            pass
    return path


def format_summary(report: dict) -> str:
    """The report as plain text (for the command line)."""
    s, change = report["summary"], report.get("change") or {}
    lines = [f"Quality check of '{report['project_id']}' ({report['created_at']} UTC): "
             f"{s['questions']} questions" + (" with answers" if report["with_answers"] else ", search only")]
    for key, label in metrics.HEADLINE:
        if s.get(key) is None:
            continue
        delta = f"  ({change[key]:+.0%} since last run)" if key in change and change[key] else ""
        lines.append(f"  {label:<42} {s[key]:.0%}{delta}")
    if s.get("answers_failed"):
        lines.append(f"  {s['answers_failed']} answer(s) could not run ({s.get('answers_failed_reason')}); "
                     f"they are left out of the answer scores")
    missed = [r for r in report["results"] if r.get("type") != "not_in_docs" and not r.get("rank")]
    if missed:
        lines.append("  Search missed:")
        lines.extend(f"    - [{r['id']}] {r['question']}  (expected {r['doc']} p.{r['pages']})" for r in missed)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="DocuMind quality check")
    ap.add_argument("--project", default="default_project")
    ap.add_argument("--answers", action="store_true", help="also check answers (about 4 AI requests a question)")
    ap.add_argument("--generate", action="store_true", help="create the test questions first (uses the AI)")
    ap.add_argument("--per-doc", type=int, default=4, help="questions per document when generating")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if args.generate:
        from app.evaluation.golden_set import generate_set
        data = generate_set(args.project, per_doc=args.per_doc)
        print(f"Created {len(data['questions'])} test questions.")
    print(format_summary(run(args.project, with_answers=args.answers, limit=args.limit)))


if __name__ == "__main__":
    main()
