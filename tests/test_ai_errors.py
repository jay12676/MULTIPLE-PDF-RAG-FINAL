"""
Tests for clear messages when the AI service cannot answer (daily limit, busy, down).

Smart questions, insights, knowledge gaps, timeline and the collection brief used to
turn such an error into an empty list, so the tab just said "nothing generated yet",
and a failed run even wiped the saved results. Now the user is told why, and the
saved results are kept.

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_ai_errors.py
"""
import unittest
import uuid
from unittest import mock

from fastapi.testclient import TestClient

from app.main import app
from app.storage.db import SessionLocal
from app.storage import models
from app.reasoning.ai_errors import AIUnavailable, ai_failure_message, raise_if_ai_down

DAILY = RuntimeError("Error code: 429 - rate_limit_exceeded on requests per day (RPD): "
                     "Limit 100, Used 100, Requested 1. Please try again in 14m24s.")
MINUTE = RuntimeError("Error code: 429 - rate_limit_exceeded on tokens per minute (TPM). "
                      "Please try again in 6.5s.")


class MessageTests(unittest.TestCase):
    def test_daily_limit(self):
        msg = ai_failure_message(DAILY)
        self.assertIn("daily request limit is used up", msg)
        self.assertIn("14m24s", msg)

    def test_daily_limit_without_a_time(self):
        msg = ai_failure_message(RuntimeError("429 rate_limit_exceeded tokens per day (TPD)"))
        self.assertIn("try again later", msg)
        self.assertNotIn("frees up", msg)

    def test_no_double_full_stop(self):
        self.assertNotIn("..", ai_failure_message(DAILY))
        self.assertNotIn("..", ai_failure_message(MINUTE))

    def test_minute_limit_is_called_busy(self):
        msg = ai_failure_message(MINUTE)
        self.assertIn("busy", msg)
        self.assertIn("6.5s", msg)
        self.assertNotIn("daily", msg)

    def test_other_errors_are_not_ai_errors(self):
        self.assertIsNone(ai_failure_message(ValueError("Expecting value: line 1 column 1")))
        raise_if_ai_down(ValueError("bad json"))           # does nothing

    def test_raise_if_ai_down(self):
        with self.assertRaises(AIUnavailable) as cm:
            raise_if_ai_down(DAILY)
        self.assertIn("daily request limit", str(cm.exception))
        self.assertEqual(ai_failure_message(cm.exception), str(cm.exception))


class GraphTests(unittest.TestCase):
    """The AI step raises instead of returning [], so the save step never wipes old results."""

    def _broken_llm(self, err=DAILY):
        return mock.Mock(invoke=mock.Mock(side_effect=err))

    def test_questions(self):
        from app.reasoning import questions_graph as g
        with mock.patch.object(g, "_llm", self._broken_llm()), self.assertRaises(AIUnavailable):
            g.generate_questions({"project_id": "p", "doc_ids": [], "topic": "", "context": "some text", "questions": []})

    def test_insights(self):
        from app.reasoning import insights_graph as g
        with mock.patch.object(g, "_llm", self._broken_llm()), self.assertRaises(AIUnavailable):
            g.mine_insights({"project_id": "p", "doc_ids": [], "topic": "", "evidence": "x",
                             "doc_map": {"d": "a.pdf"}, "insights": []})

    def test_gaps(self):
        from app.reasoning import gap_graph as g
        with mock.patch.object(g, "_llm", self._broken_llm()), self.assertRaises(AIUnavailable):
            g.identify_gaps({"project_id": "p", "doc_ids": [],
                             "doc_summaries": [{"filename": "a.pdf", "summary": "s"}], "gaps": []})

    def test_timeline(self):
        from app.reasoning import timeline_graph as g
        doc = {"filename": "a.pdf", "year": "2020", "year_source": "", "year_evidence": "",
               "year_confidence": "high", "passages": [(1, "text")]}
        with mock.patch.object(g, "_llm", self._broken_llm()), self.assertRaises(AIUnavailable):
            g.order_timeline({"project_id": "p", "doc_ids": [], "doc_texts": [doc],
                              "raw_events": [], "timeline": []})

    def test_a_bad_reply_still_gives_an_empty_list(self):
        """Not an AI-service problem (the model replied badly): behaviour unchanged."""
        from app.reasoning import questions_graph as g
        llm = mock.Mock(invoke=mock.Mock(return_value=mock.Mock(content="not json")))
        with mock.patch.object(g, "_llm", llm):
            out = g.generate_questions({"project_id": "p", "doc_ids": [], "topic": "",
                                        "context": "some text", "questions": []})
        self.assertEqual(out["questions"], [])


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.pid = f"aierr-{uuid.uuid4().hex[:8]}"
        self.client = TestClient(app)

    def tearDown(self):
        db = SessionLocal()
        for model in (models.KnowledgeGap, models.SmartQuestion, models.Insight):
            db.query(model).filter_by(project_id=self.pid).delete()
        db.commit(); db.close()

    def _check_503(self, resp):
        self.assertEqual(resp.status_code, 503)
        self.assertIn("daily request limit is used up", resp.json()["detail"])

    def test_feature_routes_say_why(self):
        from app.api.routes import questions, insights, gaps, timeline
        down = mock.Mock(side_effect=AIUnavailable(ai_failure_message(DAILY)))
        for module, chain, url in ((questions, "questions_chain", "/questions/run"),
                                   (insights, "insights_chain", "/insights/run"),
                                   (gaps, "gap_chain", "/gaps/run"),
                                   (timeline, "timeline_chain", "/timeline")):
            with self.subTest(url=url), mock.patch.object(getattr(module, chain), "invoke", down):
                self._check_503(self.client.post(url, params={"project_id": self.pid}))

    def test_saved_questions_survive_a_failed_run(self):
        from app.reasoning import questions_graph as g
        db = SessionLocal()
        db.add(models.SmartQuestion(project_id=self.pid, question="Old question?", category="smart"))
        db.commit(); db.close()
        # Real graph; only the context loader and the model are faked.
        with mock.patch.object(g, "_llm", mock.Mock(invoke=mock.Mock(side_effect=DAILY))), \
             mock.patch.object(g, "load_context", lambda st: {**st, "context": "text"}):
            chain = g.build_questions_graph()
            with mock.patch("app.api.routes.questions.questions_chain", chain):
                self._check_503(self.client.post("/questions/run", params={"project_id": self.pid}))
        kept = [q["question"] for q in self.client.get("/questions", params={"project_id": self.pid}).json()]
        self.assertEqual(kept, ["Old question?"])

    def test_other_errors_give_500_with_a_plain_message(self):
        from app.api.routes import gaps
        with mock.patch.object(gaps.gap_chain, "invoke", side_effect=KeyError("x")):
            resp = self.client.post("/gaps/run", params={"project_id": self.pid})
        self.assertEqual(resp.status_code, 500)
        self.assertIn("Something went wrong", resp.json()["detail"])

    def test_brief(self):
        from app.api.routes import brief
        db = SessionLocal()
        doc = models.Document(doc_id=str(uuid.uuid4()), project_id=self.pid, filename="a.pdf", status="indexed")
        db.add(doc); db.commit(); doc_id = doc.doc_id; db.close()
        try:
            with mock.patch.object(brief, "_llm", mock.Mock(invoke=mock.Mock(side_effect=DAILY))):
                self._check_503(self.client.post("/brief", params={"project_id": self.pid}))
        finally:
            db = SessionLocal(); db.query(models.Document).filter_by(doc_id=doc_id).delete(); db.commit(); db.close()

    def test_chat_message(self):
        from app.api.routes import query
        self.assertIn("daily request limit", query._error_message(DAILY))
        self.assertIn("busy", query._error_message(MINUTE))
        self.assertIn("Server error", query._error_message(RuntimeError("anything else")))


if __name__ == "__main__":
    unittest.main(verbosity=1)
