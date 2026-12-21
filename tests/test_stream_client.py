"""Tests for the frontend stream client (frontend/api_client.py).

Run from the project root:  python -m unittest tests.test_stream_client -v
"""
import json
import unittest

from frontend.api_client import APIClient


class _Resp:
    def __init__(self, events=None, ok=True, status=200, text=""):
        self.ok, self.status_code, self.text = ok, status, text
        self._lines = []
        for e in events or []:
            self._lines.append(b"" if False else ("data: " + (e if isinstance(e, str) else json.dumps(e))).encode())
            self._lines.append(b"")

    def iter_lines(self):
        return iter(self._lines)


api = APIClient("http://x")


class StreamClientTests(unittest.TestCase):
    def test_events_come_through_in_order_and_stop_at_done(self):
        r = _Resp([{"type": "status", "stage": "searching"}, {"type": "token", "content": "Hi "},
                   {"type": "token", "content": "there"}, {"type": "metadata", "confidence": 0.5},
                   "[DONE]", {"type": "token", "content": "ignored"}])
        kinds = [e["type"] for e in api.iter_stream(r)]
        self.assertEqual(kinds, ["status", "token", "token", "metadata"])

    def test_parse_stream_joins_tokens_and_ignores_status(self):
        r = _Resp([{"type": "status", "stage": "x"}, {"type": "token", "content": "a"},
                   {"type": "token", "content": "b"}, {"type": "metadata", "confidence": 0.9}, "[DONE]"])
        text, meta = api.parse_stream(r)
        self.assertEqual(text, "ab")
        self.assertEqual(meta["confidence"], 0.9)

    def test_replace_flag_discards_the_partial_answer(self):
        r = _Resp([{"type": "token", "content": "partial "},
                   {"type": "token", "content": "ERR", "replace": True},
                   {"type": "metadata", "citations": []}, "[DONE]"])
        self.assertEqual(api.parse_stream(r)[0], "ERR")

    def test_bad_json_lines_are_skipped(self):
        r = _Resp(["{not json", {"type": "token", "content": "ok"}, "[DONE]"])
        self.assertEqual(api.parse_stream(r)[0], "ok")

    def test_http_error_becomes_a_readable_message(self):
        text, meta = api.parse_stream(_Resp(ok=False, status=500, text="boom"))
        self.assertIn("Server error (500)", text)
        self.assertEqual(meta, {})

    def test_rate_limit_http_error(self):
        text, _ = api.parse_stream(_Resp(ok=False, status=429, text=""))
        self.assertIn("Rate limit", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
