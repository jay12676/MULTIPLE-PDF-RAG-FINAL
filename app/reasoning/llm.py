"""
One place that creates the AI model for every feature, with a backup model.

When the main model (settings.GROQ_MODEL) cannot answer, the same request goes to the backup
model (settings.GROQ_BACKUP_MODEL). GROQ counts limits per model, so the backup has its own
daily allowance: when the main model's 100 requests a day are used up, the app keeps working
(a little less smart) instead of stopping.

Switches to the backup when the main model
  * has used up its daily limit,
  * is still busy after the client's own waits (per-minute limit),  [unless on_busy=False]
  * cannot be reached, times out, has a server error, or no longer exists (retired model).
Never for a refused API key (the backup uses the same key) or a bad request.

If the backup fails too, the MAIN model's error is raised, so the messages the user sees
("the AI's daily limit is used up ...") stay the same as without a backup.

GROQ_BACKUP_MODEL= (empty) turns the backup off.
"""
import logging
import threading
import time
from typing import Iterator, Optional

import groq
from langchain_groq import ChatGroq

from app.config import settings
from app.reasoning.ai_errors import is_daily_limit, is_rate_limit

logger = logging.getLogger(__name__)

BACKUP_NOTICE_SECONDS = 20 * 60     # the UI says "backup in use" this long after the last switch

_state_lock = threading.Lock()
_last_switch = {"at": 0.0, "reason": ""}


def _reason(err: Exception) -> Optional[str]:
    """Why the backup should answer instead, or None if it should not."""
    text = str(err)
    if is_rate_limit(err):
        return "daily limit" if is_daily_limit(text) else "busy"
    if isinstance(err, (groq.APIConnectionError, groq.APITimeoutError, groq.InternalServerError)):
        return "unreachable"
    if isinstance(err, groq.NotFoundError) or "model_not_found" in text:
        return "model not found"
    return None


def _note_switch(reason: str, model: str) -> None:
    with _state_lock:
        first = time.time() - _last_switch["at"] > BACKUP_NOTICE_SECONDS
        _last_switch.update(at=time.time(), reason=reason)
    if first:
        logger.warning(f"[llm] main model {settings.GROQ_MODEL} unavailable ({reason}); "
                       f"using the backup model {model}")


def backup_status() -> dict:
    """For the UI: is the backup model answering right now (switched in the last 20 minutes)?"""
    with _state_lock:
        at, reason = _last_switch["at"], _last_switch["reason"]
    active = bool(settings.GROQ_BACKUP_MODEL) and at > 0 and time.time() - at < BACKUP_NOTICE_SECONDS
    return {"main_model": settings.GROQ_MODEL, "backup_model": settings.GROQ_BACKUP_MODEL or None,
            "backup_active": active, "reason": reason if active else ""}


class ModelWithBackup:
    """`invoke` and `stream` like a LangChain chat model, trying the backup when the main fails."""

    def __init__(self, main, backup, backup_model: str, on_busy: bool = True):
        self.main, self.backup, self.backup_model, self.on_busy = main, backup, backup_model, on_busy

    def _should_switch(self, err: Exception) -> Optional[str]:
        reason = _reason(err)
        if reason == "busy" and not self.on_busy:
            return None
        return reason

    def invoke(self, *args, **kwargs):
        try:
            return self.main.invoke(*args, **kwargs)
        except Exception as main_err:
            reason = self._should_switch(main_err)
            if not reason:
                raise
            _note_switch(reason, self.backup_model)
            try:
                return self.backup.invoke(*args, **kwargs)
            except Exception as backup_err:
                logger.warning(f"[llm] backup model failed too: {str(backup_err)[:200]}")
                raise main_err from backup_err

    def stream(self, *args, **kwargs) -> Iterator:
        """Switch only if the main model fails before its first word (never mid-answer)."""
        started = False
        try:
            for chunk in self.main.stream(*args, **kwargs):
                started = True
                yield chunk
            return
        except Exception as main_err:
            reason = None if started else self._should_switch(main_err)
            if not reason:
                raise
            _note_switch(reason, self.backup_model)
            try:
                yield from self.backup.stream(*args, **kwargs)
            except Exception as backup_err:
                logger.warning(f"[llm] backup model failed too: {str(backup_err)[:200]}")
                raise main_err from backup_err


def make_llm(temperature: float = 0, max_tokens: Optional[int] = None,
             max_retries: Optional[int] = None, on_busy: bool = True, **kwargs):
    """
    The chat model every feature uses: the main model, with the backup behind it.

    on_busy=False: a per-minute limit is NOT a reason to switch (for callers that wait it out
    themselves, like the contradiction scan); a daily limit or an outage still is.
    """
    opts = {"temperature": temperature, **kwargs}
    if max_tokens is not None:
        opts["max_tokens"] = max_tokens
    if max_retries is not None:
        opts["max_retries"] = max_retries
    main = ChatGroq(model=settings.GROQ_MODEL, api_key=settings.GROQ_API_KEY, **opts)
    backup_model = (settings.GROQ_BACKUP_MODEL or "").strip()
    if not backup_model or backup_model == settings.GROQ_MODEL:
        return main
    backup = ChatGroq(model=backup_model, api_key=settings.GROQ_API_KEY, **opts)
    return ModelWithBackup(main, backup, backup_model, on_busy=on_busy)
