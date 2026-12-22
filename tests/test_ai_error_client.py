"""Tests that the frontend client keeps the reason an AI feature failed (frontend/api_client.py).

Run from the project root:  python -m unittest tests.test_ai_error_client -v
"""
import unittest
from unittest import mock

import requests

from frontend.api_client import APIClient

DAILY = "The AI service's daily request limit is used up, so nothing could be generated."


class _Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self.ok, self._body = status, status < 400, body

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.api = APIClient("http://x")

    def _call(self, resp=None, error=None):
        kw = {"side_effect": error} if error else {"return_value": resp}
        return mock.patch("frontend.api_client.requests.request", **kw)

    def test_daily_limit_reason_is_kept(self):
        for run in (lambda: self.api.run_questions("p"), lambda: self.api.run_insights("p"),
                    lambda: self.api.run_gaps("p")):
            with self._call(_Resp(503, {"detail": DAILY})):
                self.assertEqual(run(), [])
            self.assertEqual(self.api.last_error, DAILY)

    def test_success_clears_the_reason(self):
        self.api.last_error = "old"
        with self._call(_Resp(200, [{"question": "Q?"}])):
            self.assertEqual(self.api.run_questions("p"), [{"question": "Q?"}])
        self.assertEqual(self.api.last_error, "")

    def test_timeout_and_unreachable(self):
        with self._call(error=requests.Timeout()):
            self.api.run_insights("p")
        self.assertIn("took too long", self.api.last_error)
        with self._call(error=requests.ConnectionError()):
            self.api.run_gaps("p")
        self.assertIn("Could not reach the backend", self.api.last_error)

    def test_error_page_without_detail(self):
        with self._call(_Resp(502, None)):
            self.api.run_gaps("p")
        self.assertIn("HTTP 502", self.api.last_error)

    def test_timeline(self):
        with self._call(_Resp(503, {"detail": DAILY})):
            self.assertEqual(self.api.get_timeline("p"), [])
        self.assertEqual(self.api.last_timeline_error, DAILY)
        with self._call(_Resp(200, {"timeline": [{"claim": "c"}]})):
            self.assertEqual(self.api.get_timeline("p"), [{"claim": "c"}])
        self.assertEqual(self.api.last_timeline_error, "")

    def test_brief(self):
        with self._call(_Resp(503, {"detail": DAILY})):
            self.assertEqual(self.api.generate_brief("p"), {"brief": "", "error": DAILY})
        with self._call(_Resp(200, {"brief": "About causality."})):
            self.assertEqual(self.api.generate_brief("p"), {"brief": "About causality."})


if __name__ == "__main__":
    unittest.main()
