"""
Warnings when a quality score gets worse. Internal only: nothing is shown to users.

A drop of DROP_ALERT (10 points) or more since the previous run is written to
  * the log, as a line starting with "[QUALITY ALERT]"
      docker compose logs worker | grep "QUALITY ALERT"
  * data/eval/alerts.log, one line per drop, newest at the bottom.
"""
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

from app.evaluation.golden_set import EVAL_DIR

logger = logging.getLogger(__name__)

DROP_ALERT = 0.10


def alerts_path() -> str:
    return os.path.join(EVAL_DIR, "alerts.log")


def find_drops(change: Optional[Dict[str, float]], labels: Sequence[Tuple[str, str]],
               current: Optional[Dict[str, float]] = None) -> List[str]:
    """Plain sentences for every score that fell by DROP_ALERT or more."""
    drops = []
    for key, label in labels:
        delta = (change or {}).get(key)
        if isinstance(delta, (int, float)) and delta <= -DROP_ALERT:
            now = (current or {}).get(key)
            was = now - delta if isinstance(now, (int, float)) else None
            span = f" from {was:.2f} to {now:.2f}" if was is not None else f" by {-delta:.2f}"
            drops.append(f"{label} dropped{span}")
    return drops


def raise_alerts(project_id: str, check: str, drops: List[str]) -> None:
    """Log the drops and append them to data/eval/alerts.log (does nothing when empty)."""
    if not drops:
        return
    stamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"{stamp} [{project_id}] {check}: {d}" for d in drops]
    for line in lines:
        logger.warning(f"[QUALITY ALERT] {line}")
    try:
        os.makedirs(EVAL_DIR, exist_ok=True)
        with open(alerts_path(), "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except OSError as e:
        logger.warning(f"Could not write {alerts_path()}: {e}")
