from celery import Celery
from celery.schedules import crontab
from app.config import settings

celery_app = Celery(
    "documind",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,

    # lets us poll task progress via GET /jobs/{id}
    task_track_started=True,

    # ── Latency optimisations ─────────────────────────────────────────────
    # Run 2 workers in parallel so post-processing tasks (gaps, contradictions)
    # can execute concurrently with the next upload's main ingest task.
    worker_concurrency=2,

    # Prefetch only 1 task per worker — prevents a slow gaps/contradiction
    # task from blocking a fast ingest task in the same worker slot.
    worker_prefetch_multiplier=1,

    # Keep task results for 1 hour (enough for the Streamlit progress bar).
    result_expires=3600,

    # Use a fair round-robin schedule so quick tasks aren't starved by long ones.
    task_acks_late=True,
)

# ── Internal quality checks on a timetable (run by the worker's built-in beat, -B) ──
# Times are UTC: 20:30 UTC = 02:00 in India, so the checks run while nobody is chatting.
_schedule: dict = {}
if settings.AUTO_QUALITY_CHECKS:
    _schedule.update({
        # free (no AI requests): search check of every project that has test questions
        "quality-nightly": {
            "task": "quality_nightly",
            "schedule": crontab(hour=20, minute=30),
        },
        # RAGAS: Saturday 21:30 UTC = Sunday 03:00 in India
        "quality-weekly-ragas": {
            "task": "quality_weekly_ragas",
            "schedule": crontab(day_of_week="sat", hour=21, minute=30),
        },
    })
# Charts that got only their text (the image model was busy): described properly every night,
# 21:00 UTC = 02:30 in India, within the image model's daily limit, until all are done.
if settings.AUTO_IMPROVE_CHARTS:
    _schedule["improve-weak-charts"] = {
        "task": "improve_weak_charts",
        "schedule": crontab(hour=21, minute=0),
    }
celery_app.conf.beat_schedule = _schedule
