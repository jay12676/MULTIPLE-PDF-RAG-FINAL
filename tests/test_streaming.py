"""Tests for the live streaming endpoint generator (no network, no LLM).

Run inside the backend container (the tests/ folder is not baked into the image):
    docker compose exec -T backend python -W ignore - < tests/test_streaming.py
"""
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from app.api.routes import query as q


def _events(gen):
    out = []
    for raw in gen:
        assert raw.startswith("data: ") and raw.endswith("\n\n"), raw
        body = raw[6:-2]
        out.append("[DONE]" if body == "[DONE]" else json.loads(body))
    return out


def _req():
    return q.QueryRequest(question="What is X?", project_id="p", session_id="s")


def _state():
    return {"user_query": "What is X?", "retrieved_chunks": [SimpleNamespace(score=5.0)] * 3}


class StreamLiveTests(unittest.TestCase):
    def _run(self, tokens, fail_after=None, formatter=None):
        def fake_stream(state):
            yield "thinking", None
            for i, t in enumerate(tokens):
                if fail_after is not None and i == fail_after:
                    raise RuntimeError("boom")
                yield "token", t

        fmt = formatter or (lambda s: {**s, "citations": [{"number": 1}], "follow_up_questions": ["next?"],
                                       "confidence": 0.76, "confidence_detail": {"claims": 1, "backed": 1}})
        with mock.patch.object(q, "prepare_chain") as chain, \
             mock.patch.object(q, "stream_answer", fake_stream), \
             mock.patch.object(q, "formatter_node", fmt), \
             mock.patch.object(q.session_manager, "add_turn") as add_turn, \
             mock.patch.object(q, "_save_chat") as save_chat, \
             mock.patch.object(q, "_save_audit") as audit:
            # the saved chat must follow the same rule as the audit log: finished answers only
            audit.side_effect = lambda *a, **k: self.assertEqual(save_chat.call_count, 1)
            chain.invoke.return_value = _state()
            events = _events(q._stream_live(_req(), _state()))
        return events, add_turn, audit

    def test_happy_path_order_and_content(self):
        events, add_turn, audit = self._run(["Hello ", "world [1]"])
        kinds = [e["type"] if isinstance(e, dict) else e for e in events]
        self.assertEqual(kinds, ["status", "status", "token", "token", "status", "metadata", "[DONE]"])
        self.assertEqual([e["stage"] for e in events if isinstance(e, dict) and e["type"] == "status"],
                         ["searching", "reasoning", "sources"])
        self.assertEqual("".join(e["content"] for e in events if isinstance(e, dict) and e["type"] == "token"),
                         "Hello world [1]")
        meta = events[-2]
        self.assertEqual(meta["citations"], [{"number": 1}])
        self.assertEqual(meta["follow_up_questions"], ["next?"])
        self.assertEqual(meta["confidence_detail"], {"claims": 1, "backed": 1})
        self.assertEqual(meta["confidence"], round(0.05 + 15 / 20 * 0.94, 2))

    def test_finished_answer_is_saved_once(self):
        _, add_turn, audit = self._run(["Hi ", "there"])
        add_turn.assert_called_once_with("s", "What is X?", "Hi there")
        audit.assert_called_once()
        self.assertEqual(audit.call_args[0][1]["final_answer"], "Hi there")

    def test_failure_midway_replaces_partial_and_saves_nothing(self):
        events, add_turn, audit = self._run(["part one ", "part two"], fail_after=1)
        tokens = [e for e in events if isinstance(e, dict) and e["type"] == "token"]
        self.assertTrue(tokens[-1]["replace"])
        self.assertIn("Server error", tokens[-1]["content"])
        self.assertEqual(events[-1], "[DONE]")
        add_turn.assert_not_called()
        audit.assert_not_called()

    def test_failure_before_any_token_does_not_ask_to_replace(self):
        events, add_turn, _ = self._run(["x"], fail_after=0)
        tok = [e for e in events if isinstance(e, dict) and e["type"] == "token"][-1]
        self.assertFalse(tok["replace"])
        add_turn.assert_not_called()

    def test_empty_answer_is_an_error_not_a_blank_bubble(self):
        events, add_turn, _ = self._run(["  "])
        tok = [e for e in events if isinstance(e, dict) and e["type"] == "token"][-1]
        self.assertIn("Server error", tok["content"])
        add_turn.assert_not_called()

    def test_formatter_failure_discards_the_turn(self):
        def bad(_s):
            raise ValueError("formatter down")
        events, add_turn, audit = self._run(["fine answer"], formatter=bad)
        self.assertEqual(events[-1], "[DONE]")
        add_turn.assert_not_called()
        audit.assert_not_called()

    def test_rate_limit_text(self):
        msg = q._error_message(RuntimeError("Error 429 rate_limit_exceeded. Please try again in 7m12s."))
        self.assertIn("busy", msg)          # a per-minute limit, not the daily one
        self.assertIn("7m12s", msg)
        daily = q._error_message(RuntimeError("429 rate_limit_exceeded requests per day (RPD). Please try again in 14m24s."))
        self.assertIn("daily request limit", daily)
        self.assertIn("Server error", q._error_message(RuntimeError("anything else")))


if __name__ == "__main__":
    unittest.main(argv=["streaming"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
