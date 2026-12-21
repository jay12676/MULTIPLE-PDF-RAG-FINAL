import json
import logging

import redis

from app.config import settings

logger = logging.getLogger(__name__)

_redis = redis.from_url(settings.REDIS_URL, decode_responses=True)

SESSION_TTL  = 3600   # conversation expires after 1 hour of inactivity
MAX_MESSAGES = 20     # keep last 20 messages (10 turns)


def _key(session_id: str) -> str:
    # "v2": the history is a Redis LIST (it used to be one JSON string under
    # "session:<id>"). A new name means an old string value can never clash
    # with the list commands; old values simply expire after SESSION_TTL.
    return f"session:v2:{session_id}"


class SessionManager:
    """
    Stores conversation history per session_id in Redis.

    Why Redis?
    - Fast reads/writes (in-memory)
    - Automatic expiry via TTL — no manual cleanup needed
    - Each Celery worker and FastAPI instance shares the same Redis
      so sessions work correctly even with multiple processes

    Why a list and not one JSON blob?
    The old code read the whole history, appended a turn, and wrote it all back.
    Two requests in the same session at the same moment both read the same
    history, and the later write erased the other's turn (40 simultaneous turns
    kept only 5). A list is appended to with a single atomic command, so no
    request ever reads before it writes and no turn can be lost.
    """

    def get_history(self, session_id: str) -> list:
        """Return the message history for a session (oldest first)."""
        try:
            raw = _redis.lrange(_key(session_id), 0, -1)
            return [json.loads(item) for item in raw]
        except Exception as e:
            logger.warning(f"Failed to read session {session_id}: {e}")
            return []

    def add_turn(self, session_id: str, question: str, answer: str):
        """Append one user+assistant turn, trim to the rolling window, reset the TTL."""
        try:
            key = _key(session_id)
            # One transaction (MULTI/EXEC). The two messages go in with a single RPUSH,
            # so a turn is never split by another request's turn.
            pipe = _redis.pipeline(transaction=True)
            pipe.rpush(
                key,
                json.dumps({"role": "user",      "content": question}),
                json.dumps({"role": "assistant", "content": answer}),
            )
            pipe.ltrim(key, -MAX_MESSAGES, -1)      # rolling window: keep the newest
            pipe.expire(key, SESSION_TTL)
            pipe.execute()
        except Exception as e:
            logger.warning(f"Failed to save session {session_id}: {e}")

    def clear(self, session_id: str):
        """Delete a session (user clicks 'New Chat')."""
        _redis.delete(_key(session_id), f"session:{session_id}")   # new list + any old-format key


session_manager = SessionManager()
