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

Behind both GROQ models sits a last resort at ANOTHER provider (OTHER_PROVIDER_URL / _KEY /
_MODEL, any OpenAI-compatible service), so the app keeps answering even when GROQ itself is
down. It is off until OTHER_PROVIDER_KEY is set. The order is: main -> GROQ backup -> other
provider, each step taken by the same rules.

A switch is remembered in this process and in Redis (BACKUP_SWITCH_KEY), so a switch made by the
worker (contradiction scan, gaps, source guides) is also shown by the API's GET /ai/status.
"""
import json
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

BACKUP_SWITCH_KEY = "llm:backup_switch"  # {"at": unix time, "reason": ...}, shared by API and worker

_state_lock = threading.Lock()
_last_switch = {"at": 0.0, "reason": "", "model": ""}


def _redis():
    import redis
    return redis.Redis.from_url(settings.REDIS_URL, socket_timeout=2, socket_connect_timeout=2)


def _share_switch(at: float, reason: str, model: str = "") -> None:
    try:
        _redis().set(BACKUP_SWITCH_KEY, json.dumps({"at": at, "reason": reason, "model": model}),
                     ex=BACKUP_NOTICE_SECONDS)
    except Exception as e:                       # a notice only: never break the answer
        logger.warning(f"[llm] could not share the backup switch: {e}")


def _shared_switch() -> dict:
    try:
        raw = _redis().get(BACKUP_SWITCH_KEY)
        data = json.loads(raw) if raw else {}
        return {"at": float(data.get("at") or 0.0), "reason": str(data.get("reason") or ""),
                "model": str(data.get("model") or "")}
    except Exception:
        return {"at": 0.0, "reason": "", "model": ""}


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
    now = time.time()
    with _state_lock:
        first = (now - _last_switch["at"] > BACKUP_NOTICE_SECONDS
                 or model != _last_switch.get("model"))          # e.g. now the other provider
        _last_switch.update(at=now, reason=reason, model=model)
    _share_switch(now, reason, model)
    if first:
        logger.warning(f"[llm] switching to {model}: the model before it is unavailable ({reason}); "
                       f"main model: {settings.GROQ_MODEL}")


def backup_status() -> dict:
    """For the UI: is the backup model answering right now (switched in the last 20 minutes,
    in this process or in another one, e.g. the worker)?"""
    with _state_lock:
        at, reason, model = _last_switch["at"], _last_switch["reason"], _last_switch.get("model", "")
    shared = _shared_switch()
    if shared["at"] > at:
        at, reason, model = shared["at"], shared["reason"], shared["model"]
    any_backup = bool(settings.GROQ_BACKUP_MODEL) or other_provider_on()
    active = any_backup and at > 0 and time.time() - at < BACKUP_NOTICE_SECONDS
    other = active and other_provider_on() and model == other_provider_label()
    return {"main_model": settings.GROQ_MODEL, "backup_model": settings.GROQ_BACKUP_MODEL or None,
            "other_provider": other_provider_label() if other_provider_on() else None,
            "backup_active": active, "reason": reason if active else "",
            "answering_model": model if active else "", "other_provider_active": other}


def other_provider_on() -> bool:
    return bool((settings.OTHER_PROVIDER_KEY or "").strip() and (settings.OTHER_PROVIDER_MODEL or "").strip())


def other_provider_label() -> str:
    """e.g. "gpt-oss-120b at api.cerebras.ai" (shown in the sidebar and the logs)."""
    host = (settings.OTHER_PROVIDER_URL or "").split("//")[-1].split("/")[0]
    return f"{settings.OTHER_PROVIDER_MODEL} at {host}" if host else settings.OTHER_PROVIDER_MODEL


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
    # The chain, last resort first: each model gets the next one behind it.
    chain, chain_name = None, ""
    if other_provider_on():
        from langchain_openai import ChatOpenAI
        chain = ChatOpenAI(model=settings.OTHER_PROVIDER_MODEL, api_key=settings.OTHER_PROVIDER_KEY,
                           base_url=settings.OTHER_PROVIDER_URL or None, **opts)
        chain_name = other_provider_label()
    backup_model = (settings.GROQ_BACKUP_MODEL or "").strip()
    if backup_model and backup_model != settings.GROQ_MODEL:
        backup = ChatGroq(model=backup_model, api_key=settings.GROQ_API_KEY, **opts)
        chain = (ModelWithBackup(backup, chain, chain_name, on_busy=on_busy)
                 if chain is not None else backup)
        chain_name = backup_model
    main = ChatGroq(model=settings.GROQ_MODEL, api_key=settings.GROQ_API_KEY, **opts)
    if chain is None:
        return main
    return ModelWithBackup(main, chain, chain_name, on_busy=on_busy)
