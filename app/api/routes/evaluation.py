"""
The quality check ("report card") of a project: its test questions and its reports.

    GET  /eval/report?project_id=...      newest report (+ the one before, for comparison)
    GET  /eval/questions?project_id=...   the test questions
    POST /eval/questions?project_id=...   create test questions with the AI (background job)
    POST /eval/run?project_id=...&answers=false
                                          run the check (background job; answers=true costs
                                          about 4 AI requests a question)
    GET  /eval/ragas?project_id=...       newest RAGAS report (internal: no UI shows it)
    POST /eval/ragas/run?project_id=...&limit=5
                                          run the RAGAS check (background job)
Jobs are followed with GET /jobs/{job_id}. The Quality tab is shown only with ?dev=1.
"""
from fastapi import APIRouter, HTTPException

from app.evaluation.golden_set import load_set
from app.evaluation.runner import latest_reports
from app.storage.project_names import check_project_id

router = APIRouter()


def _strip(report: dict) -> dict:
    """The report without the long retrieved-passage lists (kept on disk, not needed by the UI)."""
    return {**report, "results": [{k: v for k, v in r.items() if k != "retrieved"} | {
        "top": (r.get("retrieved") or [])[:3]} for r in report.get("results", [])]}


@router.get("/eval/report")
def get_report(project_id: str):
    check_project_id(project_id)
    reports = latest_reports(project_id, 2)
    return {"latest": _strip(reports[0]) if reports else None,
            "previous_summary": reports[1]["summary"] if len(reports) > 1 else None}


@router.get("/eval/questions")
def get_questions(project_id: str):
    check_project_id(project_id)
    data = load_set(project_id)
    return data or {"project_id": project_id, "questions": []}


@router.post("/eval/questions")
def create_questions(project_id: str, per_doc: int = 4):
    from app.workers.tasks import generate_eval_set_task
    check_project_id(project_id)
    per_doc = max(1, min(per_doc, 10))
    task = generate_eval_set_task.delay(project_id, per_doc)
    return {"status": "queued", "job_id": task.id}


@router.post("/eval/run")
def run_check(project_id: str, answers: bool = False, limit: int = 0):
    from app.workers.tasks import run_eval_task
    check_project_id(project_id)
    data = load_set(project_id)
    if not data or not data.get("questions"):
        raise HTTPException(status_code=409, detail="Create the test questions first.")
    task = run_eval_task.delay(project_id, answers, limit or None)
    return {"status": "queued", "job_id": task.id, "questions": len(data["questions"])}


@router.get("/eval/ragas")
def get_ragas_report(project_id: str):
    from app.evaluation.ragas_eval import latest_ragas_reports
    check_project_id(project_id)
    reports = latest_ragas_reports(project_id, 1)
    return {"latest": reports[0] if reports else None}


@router.post("/eval/ragas/run")
def run_ragas_check(project_id: str, limit: int = 0):
    from app.workers.tasks import run_ragas_task
    check_project_id(project_id)
    data = load_set(project_id)
    if not data or not data.get("questions"):
        raise HTTPException(status_code=409, detail="Create the test questions first.")
    limit = max(1, min(limit, 20)) if limit else None
    task = run_ragas_task.delay(project_id, limit)
    return {"status": "queued", "job_id": task.id}
