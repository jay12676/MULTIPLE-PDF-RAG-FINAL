"""
Plain-language messages for when the AI service (Groq) cannot answer.

Every AI feature (smart questions, insights, knowledge gaps, timeline, brief, chat)
uses this so the user sees *why* nothing came back, instead of an empty screen:

  * daily limit used up      -> "try again later today or tomorrow"
  * per-minute limit (busy)  -> "wait a minute and try again"
  * service down / timeout   -> "could not be reached"
  * bad API key              -> "the API key was refused"

Any other error (e.g. the model replied with something that is not JSON) is not an
AI-service problem, so `ai_failure_message` returns None for it.
"""
import re
from typing import Optional

import groq


class AIUnavailable(Exception):
    """The AI service could not answer. `str(err)` is the message to show the user."""


_WAIT = re.compile(r"try again in\s+([0-9][0-9hms.]*)", re.IGNORECASE)


def _wait_time(text: str) -> str:
    """ "14m24s" from "...Please try again in 14m24s." ("" if the service gave no time)."""
    m = _WAIT.search(text or "")
    return m.group(1).rstrip(".") if m else ""


def is_rate_limit(err: Exception) -> bool:
    text = str(err).lower()
    return isinstance(err, groq.RateLimitError) or "rate_limit" in text or "429" in text


def is_daily_limit(text: str) -> bool:
    return bool(re.search(r"per day|\(RPD\)|\(TPD\)", text or "", re.IGNORECASE))


def ai_failure_message(err: Exception) -> Optional[str]:
    """User-facing text if `err` means the AI service could not answer; otherwise None."""
    if isinstance(err, AIUnavailable):
        return str(err)
    text = str(err)
    if is_rate_limit(err):
        wait = _wait_time(text)
        if is_daily_limit(text):
            # The daily allowance refills a little at a time: the service's "try again in"
            # is when the NEXT single request frees up, not when everything works again.
            return ("The AI service's daily request limit is used up, so nothing could be generated. "
                    "It refills slowly through the day"
                    + (f" (the next request frees up in about {wait})" if wait else "")
                    + ", so try again later. Features that need several requests may need longer.")
        return ("The AI service is busy (too many requests this minute). "
                + (f"Try again in about {wait}." if wait else "Wait a minute and try again."))
    if isinstance(err, groq.AuthenticationError) or "invalid_api_key" in text.lower():
        return "The AI service refused the API key. Check GROQ_API_KEY in the .env file."
    if isinstance(err, (groq.APIConnectionError, groq.APITimeoutError)):
        return "The AI service could not be reached. Check the internet connection and try again."
    if isinstance(err, groq.InternalServerError):
        return "The AI service had a temporary problem. Try again in a minute."
    return None


def raise_if_ai_down(err: Exception) -> None:
    """Re-raise `err` as AIUnavailable when the AI service is the problem; otherwise do nothing."""
    msg = ai_failure_message(err)
    if msg:
        raise AIUnavailable(msg) from err
