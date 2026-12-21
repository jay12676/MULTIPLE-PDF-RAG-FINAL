"""
Per-project write lock shared by EVERY process (FastAPI, Celery workers).

Why it exists
-------------
The FAISS/BM25 indexes and the SQLite chunk rows of a project must change
together. Without a lock:
  * two uploads into the same project could both read "ntotal" and get the same
    FAISS positions, corrupting the position -> chunk mapping;
  * a delete (index rebuild) running while an upload finishes could silently
    drop the new document's vectors.

The lock is a Redis lock (Redis is already required for Celery), so it works
across processes AND containers regardless of the filesystem. It also expires on
its own, so a crashed holder can never block a project forever.

Use it around every write that touches the indexes:

    with project_lock(project_id):
        ...add / rebuild indexes and chunk rows...

It is re-entrant within a thread. Readers (search) do NOT take it: index files
are written atomically, so a reader always sees a complete index.
"""
import logging
import threading
from contextlib import contextmanager

import redis
from redis.exceptions import LockError

from app.config import settings

logger = logging.getLogger(__name__)

LOCK_TTL_SECONDS  = 900   # auto-release if the holder dies
LOCK_WAIT_SECONDS = 900   # how long a writer waits its turn

_registry_guard = threading.Lock()
_locks: dict = {}
_redis_client = None


def _client() -> "redis.Redis":
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.Redis.from_url(settings.REDIS_URL)
    return _redis_client


class _ProjectLock:
    def __init__(self, project_id: str):
        self._name = f"documind:index-lock:{project_id}"
        self._thread_lock = threading.RLock()   # serialises threads inside one process
        self._depth = 0
        self._redis_lock = None                 # serialises processes

    def acquire(self):
        self._thread_lock.acquire()
        try:
            if self._depth == 0:
                lock = _client().lock(
                    self._name,
                    timeout=LOCK_TTL_SECONDS,
                    blocking_timeout=LOCK_WAIT_SECONDS,
                )
                if not lock.acquire():
                    raise TimeoutError(f"Timed out waiting for index lock {self._name}")
                self._redis_lock = lock
            self._depth += 1
        except BaseException:
            self._thread_lock.release()
            raise

    def release(self):
        self._depth -= 1
        try:
            if self._depth == 0 and self._redis_lock is not None:
                try:
                    self._redis_lock.release()
                except LockError:
                    # TTL expired while we held it — nothing left to release
                    logger.warning(f"[lock] {self._name} expired before release")
                self._redis_lock = None
        finally:
            self._thread_lock.release()


@contextmanager
def project_lock(project_id: str):
    with _registry_guard:
        lock = _locks.setdefault(project_id, _ProjectLock(project_id))
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
