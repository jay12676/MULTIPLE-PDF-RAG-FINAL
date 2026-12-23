"""
Tests for the internal RAGAS check and the automatic quality checks.

No AI is called: the answers and the RAGAS scores are faked (the real RAGAS library is
only used to check that its scores are read correctly).

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_ragas_eval.py
"""
import json
import math
import os
import shutil
import tempfile
import unittest
import uuid
from unittest import mock

from fastapi.testclient import TestClient

from app.evaluation import alerts, ragas_eval
from app.evaluation.golden_set import project_dir, save_set

DAILY = RuntimeError("Error code: 429 - rate_limit_exceeded on requests per day (RPD). Please try again in 14m24s.")


def _q(i, doc, typ="fact", answer="The answer."):
    return {"id": f"q{i}", "question": f"Question {i}?", "answer": answer, "facts": ["x"],
            "type": typ, "doc": doc, "pages": [1]}


GOLDEN = [_q(1, "a.pdf"), _q(2, "a.pdf"), _q(3, "a.pdf"), _q(4, "b.pdf"), _q(5, "c.pdf"),
          _q(6, "b.pdf", answer=""),                       # no reference answer: not usable
          _q(7, "", typ="not_in_docs", answer="")]


def _answer(project_id, question):
    return {"answer": f"Answer to {question} [1]", "contexts": ["passage one", "passage two"]}


def _scorer(value):
    return lambda samples: [{"faithfulness": value, "answer_relevancy": 0.9,
                             "context_precision": 0.8, "context_recall": 1.0} for _ in samples]


class _ProjectCase(unittest.TestCase):
    def setUp(self):
        self.pid = f"ragas-{uuid.uuid4().hex[:8]}"
        save_set(self.pid, {"project_id": self.pid, "created_at": "now", "model": "m", "questions": GOLDEN})
        self.tmp = tempfile.mkdtemp()
        self.alerts_file = os.path.join(self.tmp, "alerts.log")
        self._patch = mock.patch.object(alerts, "alerts_path", lambda: self.alerts_file)
        self._patch.start()

    def tearDown(self):
        self._patch.stop()
        shutil.rmtree(project_dir(self.pid), ignore_errors=True)
        shutil.rmtree(self.tmp, ignore_errors=True)


class PickTests(unittest.TestCase):
    def test_takes_documents_in_turn(self):
        picked = ragas_eval.pick_questions({"questions": GOLDEN}, 4)
        self.assertEqual([q["id"] for q in picked], ["q1", "q4", "q5", "q2"])

    def test_skips_trick_questions_and_missing_answers(self):
        ids = [q["id"] for q in ragas_eval.pick_questions({"questions": GOLDEN}, 50)]
        self.assertNotIn("q6", ids)
        self.assertNotIn("q7", ids)
        self.assertEqual(len(ids), 5)


class RunTests(_ProjectCase):
    def test_report_scores_and_file(self):
        report = ragas_eval.run_ragas(self.pid, limit=3, answer=_answer, scorer=_scorer(1.0))
        s = report["summary"]
        self.assertEqual((s["questions"], s["scored"], s["skipped"]), (3, 3, 0))
        self.assertEqual(s["faithfulness"], 1.0)
        self.assertEqual(s["context_precision"], 0.8)
        self.assertEqual(report["judge_model"], ragas_eval.settings.RAGAS_JUDGE_MODEL)
        self.assertEqual(len(ragas_eval.list_ragas_reports(self.pid)), 1)
        self.assertEqual(report["change"], {})
        self.assertEqual(report["alerts"], [])
        self.assertFalse(os.path.exists(self.alerts_file))
        self.assertIn("Faithfulness", ragas_eval.format_report(report))

    def test_a_drop_raises_an_alert(self):
        ragas_eval.run_ragas(self.pid, limit=2, answer=_answer, scorer=_scorer(0.95))
        report = ragas_eval.run_ragas(self.pid, limit=2, answer=_answer, scorer=_scorer(0.70))
        self.assertEqual(report["change"]["faithfulness"], -0.25)
        self.assertEqual(len(report["alerts"]), 1)
        self.assertIn("from 0.95 to 0.70", report["alerts"][0])
        with open(self.alerts_file, encoding="utf-8") as f:
            line = f.read()
        self.assertIn(f"[{self.pid}] RAGAS: Faithfulness", line)
        self.assertIn("⚠", ragas_eval.format_report(report))

    def test_small_changes_do_not_alert(self):
        ragas_eval.run_ragas(self.pid, limit=2, answer=_answer, scorer=_scorer(0.95))
        report = ragas_eval.run_ragas(self.pid, limit=2, answer=_answer, scorer=_scorer(0.90))
        self.assertEqual(report["alerts"], [])

    def test_daily_limit_stops_asking(self):
        calls = []

        def failing(project_id, question):
            calls.append(question)
            raise DAILY

        report = ragas_eval.run_ragas(self.pid, limit=3, answer=failing, scorer=_scorer(1.0))
        self.assertEqual(len(calls), 1)                          # stopped after the first
        self.assertEqual(report["summary"]["skipped"], 3)
        self.assertIsNone(report["summary"]["faithfulness"])
        self.assertIn("could not be scored", ragas_eval.format_report(report))

    def test_an_incomplete_run_raises_no_alert_and_is_not_the_baseline(self):
        ragas_eval.run_ragas(self.pid, limit=2, answer=_answer, scorer=_scorer(0.95))
        partial = lambda samples: [{"faithfulness": 0.2, "answer_relevancy": None,
                                    "context_precision": None, "context_recall": None} for _ in samples]
        cut = ragas_eval.run_ragas(self.pid, limit=2, answer=_answer, scorer=partial)
        self.assertFalse(cut["complete"])
        self.assertEqual((cut["change"], cut["alerts"]), ({}, []))
        self.assertFalse(os.path.exists(self.alerts_file))
        self.assertIn("Incomplete run", ragas_eval.format_report(cut))
        # the next complete run is compared with the last COMPLETE one (0.95), not the cut one
        later = ragas_eval.run_ragas(self.pid, limit=2, answer=_answer, scorer=_scorer(0.93))
        self.assertTrue(later["complete"])
        self.assertEqual(later["change"]["faithfulness"], -0.02)

    def test_unscored_values_are_left_out(self):
        scorer = lambda samples: [{"faithfulness": None, "answer_relevancy": 0.5,
                                   "context_precision": None, "context_recall": None},
                                  {"faithfulness": 0.8, "answer_relevancy": 0.7,
                                   "context_precision": None, "context_recall": None}]
        s = ragas_eval.run_ragas(self.pid, limit=2, answer=_answer, scorer=scorer)["summary"]
        self.assertEqual(s["faithfulness"], 0.8)
        self.assertEqual(s["answer_relevancy"], 0.6)
        self.assertIsNone(s["context_precision"])
        self.assertEqual(s["unscored_values"], 5)

    def test_answer_without_passages_is_not_judged(self):
        empty = lambda p, q: {"answer": "Not in your PDFs.", "contexts": []}
        seen = []
        report = ragas_eval.run_ragas(self.pid, limit=2, answer=empty,
                                      scorer=lambda s: seen.append(s) or [])
        self.assertEqual(seen, [])
        self.assertEqual(report["summary"]["skipped"], 2)

    def test_no_questions(self):
        with self.assertRaises(ValueError):
            ragas_eval.run_ragas(f"none-{uuid.uuid4().hex[:6]}", answer=_answer, scorer=_scorer(1.0))


class ScoreReadingTests(unittest.TestCase):
    """score_samples reads RAGAS's own result table (column names, NaN = not scored)."""

    def test_columns_and_nan(self):
        import pandas as pd
        table = pd.DataFrame([{"faithfulness": 0.5, "answer_relevancy": float("nan"),
                               "llm_context_precision_with_reference": 1.0, "context_recall": 0.25}])
        fake = mock.Mock(return_value=mock.Mock(to_pandas=mock.Mock(return_value=table)))
        with mock.patch("ragas.evaluate", fake):
            out = ragas_eval.score_samples([{"question": "Q?", "answer": "It is **CC BY 4.0** [1].",
                                             "contexts": ["c"], "reference": "R"}])
        self.assertEqual(out, [{"faithfulness": 0.5, "answer_relevancy": None,
                                "context_precision": 1.0, "context_recall": 0.25}])
        kwargs = fake.call_args.kwargs
        self.assertEqual(kwargs["run_config"].max_workers, 1)
        self.assertFalse(kwargs["raise_exceptions"])
        self.assertEqual(fake.call_args.args[0].samples[0].response, "It is CC BY 4.0.")   # cleaned for the judge
        relevancy = next(m for m in kwargs["metrics"] if m.name == "answer_relevancy")
        self.assertEqual(relevancy.strictness, ragas_eval.RELEVANCY_GUESSES)
        self.assertTrue(kwargs["llm"].bypass_n)              # GROQ: one reply per request
        names = sorted(m.name for m in kwargs["metrics"])
        self.assertEqual(names, ["answer_relevancy", "context_recall", "faithfulness",
                                 "llm_context_precision_with_reference"])


class CleanAnswerTests(unittest.TestCase):
    def test_citations_bold_and_quotes_removed(self):
        self.assertEqual(ragas_eval.clean_answer('It is called **\u201cmarginalizing over B.\u201d** It sums [1].'),
                         "It is called marginalizing over B. It sums.")
        self.assertEqual(ragas_eval.clean_answer("## Result\nUses `LPCMCI` [2, 3] and [4\u20135]."),
                         "Result\nUses LPCMCI and.")
        self.assertEqual(ragas_eval.clean_answer(""), "")


class AlertTests(unittest.TestCase):
    def test_find_drops(self):
        labels = [("a", "Score A"), ("b", "Score B"), ("c", "Score C")]
        drops = alerts.find_drops({"a": -0.2, "b": -0.05, "c": 0.3}, labels, {"a": 0.6})
        self.assertEqual(drops, ["Score A dropped from 0.80 to 0.60"])
        self.assertEqual(alerts.find_drops(None, labels), [])


class AutomationTests(_ProjectCase):
    def test_projects_with_tests(self):
        from app.workers import tasks
        self.assertIn(self.pid, tasks.projects_with_tests())

    def test_after_upload_is_queued_once_per_burst(self):
        from app.workers import tasks
        taken = set()
        fake_redis = mock.Mock(set=lambda key, *a, **k: (key not in taken) and not taken.add(key))
        with mock.patch("redis.Redis.from_url", return_value=fake_redis), \
             mock.patch.object(tasks.quality_after_upload_task, "apply_async") as queue:
            self.assertTrue(tasks.schedule_check_after_upload(self.pid))
            self.assertFalse(tasks.schedule_check_after_upload(self.pid))
            self.assertFalse(tasks.schedule_check_after_upload(f"none-{uuid.uuid4().hex[:6]}"))
        queue.assert_called_once()
        self.assertEqual(queue.call_args.kwargs["countdown"], 300)

    def test_search_check_alerts_on_a_drop(self):
        from app.workers import tasks
        report = {"summary": {"hit@6": 0.5}, "change": {"hit@6": -0.5}}
        with mock.patch("app.evaluation.runner.run", return_value=report):
            tasks._search_check(self.pid, "nightly")
        with open(self.alerts_file, encoding="utf-8") as f:
            self.assertIn("search check (nightly): Search finds the right page dropped from 1.00 to 0.50", f.read())

    def test_timetable(self):
        from app.workers.celery_app import celery_app
        schedule = celery_app.conf.beat_schedule
        self.assertEqual(schedule["quality-nightly"]["task"], "quality_nightly")
        self.assertEqual(schedule["quality-weekly-ragas"]["task"], "quality_weekly_ragas")
        for name in ("quality_nightly", "quality_weekly_ragas", "quality_after_upload", "run_ragas"):
            self.assertIn(name, celery_app.tasks)


class ApiTests(_ProjectCase):
    def test_endpoints(self):
        from app.main import app
        client = TestClient(app)
        self.assertEqual(client.get("/eval/ragas", params={"project_id": self.pid}).json(), {"latest": None})
        with mock.patch("app.workers.tasks.run_ragas_task.delay", return_value=mock.Mock(id="job-1")) as d:
            out = client.post("/eval/ragas/run", params={"project_id": self.pid, "limit": 99}).json()
        self.assertEqual(out["job_id"], "job-1")
        self.assertEqual(d.call_args.args, (self.pid, 20))           # capped at 20
        missing = client.post("/eval/ragas/run", params={"project_id": f"none-{uuid.uuid4().hex[:6]}"})
        self.assertEqual(missing.status_code, 409)


if __name__ == "__main__":
    unittest.main(verbosity=1)
