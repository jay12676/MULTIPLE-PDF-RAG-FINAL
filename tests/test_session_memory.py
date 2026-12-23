"""Tests for chat history in Redis (app/memory/session_manager.py).

Needs Redis, so run inside the backend container (the tests/ folder is not baked
into the image):
    docker compose exec -T backend python -W ignore - < tests/test_session_memory.py
"""
import threading
import unittest
import uuid
from unittest import mock

from app.memory import session_manager as sm


def _burst(manager, sid, n):
    """n turns added at the same instant from n threads."""
    barrier = threading.Barrier(n)

    def go(i):
        barrier.wait()
        manager.add_turn(sid, f"q{i}", f"a{i}")

    threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def _assert_pairs_intact(test, history):
    """Every user message is immediately followed by ITS assistant answer."""
    test.assertEqual(len(history) % 2, 0)
    for i in range(0, len(history), 2):
        u, a = history[i], history[i + 1]
        test.assertEqual(u["role"], "user")
        test.assertEqual(a["role"], "assistant")
        test.assertEqual(u["content"][1:], a["content"][1:], f"turn split apart: {u} / {a}")


class SessionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.m = sm.SessionManager()
        self.sid = f"test-{uuid.uuid4().hex[:10]}"
        self._cap = mock.patch.object(sm, "MAX_MESSAGES", 1000)
        self._cap.start()

    def tearDown(self):
        self._cap.stop()
        self.m.clear(self.sid)

    def test_simultaneous_turns_are_all_kept(self):
        _burst(self.m, self.sid, 40)
        h = self.m.get_history(self.sid)
        self.assertEqual(len(h), 80, "turns were lost")
        self.assertEqual({x["content"] for x in h if x["role"] == "user"}, {f"q{i}" for i in range(40)})
        _assert_pairs_intact(self, h)

    def test_repeated_bursts_never_lose_a_turn(self):
        for _ in range(5):
            self.m.clear(self.sid)
            _burst(self.m, self.sid, 30)
            self.assertEqual(len(self.m.get_history(self.sid)), 60)

    def test_one_session_does_not_touch_another(self):
        other = f"test-{uuid.uuid4().hex[:10]}"
        try:
            _burst(self.m, self.sid, 10)
            self.m.add_turn(other, "mine", "mine")
            self.assertEqual(len(self.m.get_history(self.sid)), 20)
            self.assertEqual(self.m.get_history(other)[0]["content"], "mine")
        finally:
            self.m.clear(other)

    def test_order_within_one_conversation_is_kept(self):
        for i in range(6):
            self.m.add_turn(self.sid, f"q{i}", f"a{i}")
        h = self.m.get_history(self.sid)
        self.assertEqual([x["content"] for x in h[::2]], [f"q{i}" for i in range(6)])

    def test_rolling_window_keeps_the_newest_messages(self):
        with mock.patch.object(sm, "MAX_MESSAGES", 20):
            for i in range(15):
                self.m.add_turn(self.sid, f"q{i}", f"a{i}")
            h = self.m.get_history(self.sid)
        self.assertEqual(len(h), 20)
        self.assertEqual(h[0], {"role": "user", "content": "q5"})
        self.assertEqual(h[-1], {"role": "assistant", "content": "a14"})

    def test_rolling_window_holds_under_a_burst(self):
        with mock.patch.object(sm, "MAX_MESSAGES", 20):
            _burst(self.m, self.sid, 40)
            h = self.m.get_history(self.sid)
        self.assertEqual(len(h), 20)
        _assert_pairs_intact(self, h)

    def test_ttl_is_set_and_refreshed(self):
        self.m.add_turn(self.sid, "q", "a")
        ttl = sm._redis.ttl(sm._key(self.sid))
        self.assertTrue(0 < ttl <= sm.SESSION_TTL, ttl)
        sm._redis.expire(sm._key(self.sid), 30)
        self.m.add_turn(self.sid, "q2", "a2")
        self.assertGreater(sm._redis.ttl(sm._key(self.sid)), 3000)

    def test_clear_removes_history_and_any_old_format_key(self):
        self.m.add_turn(self.sid, "q", "a")
        sm._redis.set(f"session:{self.sid}", '[{"role":"user","content":"old"}]')
        self.m.clear(self.sid)
        self.assertEqual(self.m.get_history(self.sid), [])
        self.assertIsNone(sm._redis.get(f"session:{self.sid}"))

    def test_old_format_value_does_not_break_the_new_code(self):
        sm._redis.set(f"session:{self.sid}", '[{"role":"user","content":"old"}]', ex=60)
        self.assertEqual(self.m.get_history(self.sid), [])
        self.m.add_turn(self.sid, "q", "a")
        self.assertEqual(len(self.m.get_history(self.sid)), 2)

    def test_a_failed_read_can_no_longer_wipe_the_history(self):
        # Old code: add_turn read first; a failed read returned [] and the write then
        # replaced the whole history with just the new turn.
        self.m.add_turn(self.sid, "q1", "a1")
        self.m.add_turn(self.sid, "q2", "a2")
        with mock.patch.object(sm._redis, "lrange", side_effect=ConnectionError("blip")):
            self.assertEqual(self.m.get_history(self.sid), [])
            self.m.add_turn(self.sid, "q3", "a3")
        self.assertEqual([x["content"] for x in self.m.get_history(self.sid)],
                         ["q1", "a1", "q2", "a2", "q3", "a3"])

    def test_redis_down_never_raises_on_read_or_write(self):
        with mock.patch.object(sm._redis, "pipeline", side_effect=ConnectionError("down")), \
             mock.patch.object(sm._redis, "lrange", side_effect=ConnectionError("down")):
            self.m.add_turn(self.sid, "q", "a")
            self.assertEqual(self.m.get_history(self.sid), [])

    def test_special_characters_survive(self):
        text = 'Quote " backslash \\ newline\n unicode ⫫ — 日本語'
        self.m.add_turn(self.sid, text, text)
        self.assertEqual([x["content"] for x in self.m.get_history(self.sid)], [text, text])


if __name__ == "__main__":
    unittest.main(argv=["session"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
