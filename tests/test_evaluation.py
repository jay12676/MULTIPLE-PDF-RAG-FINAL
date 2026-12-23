"""
Tests for the quality check (app/evaluation): scoring rules, creating test questions,
running the check and the /eval endpoints.

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_evaluation.py

Search and answers are replaced by fakes, so these cost no AI requests.
"""
import json
import os
import shutil
import tempfile
import unittest
import uuid
from unittest import mock

from app.evaluation import golden_set as G
from app.evaluation import metrics as M
from app.evaluation import runner as R


class MetricTests(unittest.TestCase):
    def test_fact_matching(self):
        self.assertTrue(M.fact_in("4,000 IU", "The upper limit is 4000 IU per day."))
        self.assertTrue(M.fact_in("the LPCMCI algorithm", "LPCMCI is an algorithm for..."))   # filler words ignored
        self.assertFalse(M.fact_in("4,000 IU", "The upper limit is 400 IU per day."))          # numbers exact
        self.assertTrue(M.fact_in("controversy", "much con- troversy"))                      # PDF line break
        self.assertFalse(M.fact_in("", "anything"))

    def test_facts_share(self):
        self.assertEqual(M.facts_share(["120", "North"], "North had 120"), 1.0)
        self.assertEqual(M.facts_share(["120", "South"], "North had 120"), 0.5)
        self.assertIsNone(M.facts_share([], "x"))

    def test_rank(self):
        got = [{"doc_id": "a", "page_number": 3}, {"doc_id": "b", "page_number": 7}, {"doc_id": "b", "page_number": 9}]
        self.assertEqual(M.first_hit_rank(got, {"b"}, [9]), 3)
        self.assertEqual(M.first_hit_rank(got, {"b"}, [8], page_slack=1), 2)
        self.assertIsNone(M.first_hit_rank(got, {"c"}, [3]))
        self.assertEqual(M.first_hit_rank(got, {"a", "b"}, [7]), 2)                         # copies count

    def test_summary(self):
        results = [
            {"type": "fact", "rank": 1, "right_doc": True, "facts_found": 1.0, "search_ms": 100},
            {"type": "fact", "rank": 4, "right_doc": True, "facts_found": 0.5, "search_ms": 300},
            {"type": "fact", "rank": None, "right_doc": False, "facts_found": 0.0, "search_ms": 200},
            {"type": "not_in_docs", "search_ms": 200},
        ]
        s = M.summarise(results)
        self.assertEqual((s["questions"], s["answerable"]), (4, 3))
        self.assertAlmostEqual(s["hit@1"], 0.333, places=3)
        self.assertAlmostEqual(s["hit@6"], 0.667, places=3)
        self.assertAlmostEqual(s["mrr"], round((1 + 0.25 + 0) / 3, 3))
        self.assertNotIn("correct", s)                                                       # no answers were checked

    def test_summary_with_answers(self):
        results = [
            {"type": "fact", "rank": 1, "answer": "x", "correct": 1.0, "cited_right": True, "grounded": True, "confidence": 0.8},
            {"type": "not_in_docs", "answer": "The documents do not cover this.", "refused_right": True},
        ]
        s = M.summarise(results)
        self.assertEqual((s["correct"], s["cited_right"], s["grounded"], s["refused_right"]), (1.0, 1.0, 1.0, 1.0))

    def test_compare(self):
        self.assertEqual(M.compare({"hit@6": 0.8, "mrr": 0.5}, {"hit@6": 0.7, "mrr": 0.5}), {"hit@6": 0.1, "mrr": 0.0})
        self.assertEqual(M.compare({"hit@6": 0.8}, None), {})


class _Project(unittest.TestCase):
    """A throwaway project with one document and a few chunks, and its own eval folder."""

    PASSAGE = ("The LPCMCI algorithm extends PCMCI to the case of latent confounders. In the "
               "simulation study it reached a recall of 0.82 at a false positive rate of 0.05, "
               "while FCI reached a recall of 0.61. The method uses a significance level of 0.01 "
               "and runs in about 40 seconds for ten variables on a laptop computer. It is "
               "recommended for climate and neuroscience data with many time lags.")

    def setUp(self):
        from app.storage.db import SessionLocal
        from app.storage import models
        self.SessionLocal, self.models = SessionLocal, models
        self.pid = f"eval-{uuid.uuid4().hex[:8]}"
        self.tmp = tempfile.mkdtemp(prefix="evaltest-")
        self._orig_dir = G.EVAL_DIR
        G.EVAL_DIR = self.tmp
        self.doc_id = str(uuid.uuid4())
        db = SessionLocal()
        db.add(models.Document(doc_id=self.doc_id, project_id=self.pid, filename="paper.pdf",
                               status="indexed", page_count=12, content_hash="h1"))
        for page in range(1, 11):
            db.add(models.Chunk(chunk_id=str(uuid.uuid4()), doc_id=self.doc_id, project_id=self.pid,
                                page_number=page, level=3, section="main",
                                text=self.PASSAGE.replace("0.82", f"0.{80 + page}"), word_count=70))
        db.commit(); db.close()

    def tearDown(self):
        G.EVAL_DIR = self._orig_dir
        shutil.rmtree(self.tmp, ignore_errors=True)
        db = self.SessionLocal()
        db.query(self.models.Chunk).filter_by(project_id=self.pid).delete()
        db.query(self.models.Document).filter_by(project_id=self.pid).delete()
        db.commit(); db.close()


class GenerateTests(_Project):
    def _fake_ask(self, prompt):
        n = prompt.count("Passage ")
        good = {"question": "In the LPCMCI simulation study, what recall did FCI reach?",
                "answer": "FCI reached 0.61.", "facts": ["0.61", "FCI"]}
        vague = {"question": "What does this passage say about the method?", "answer": "x", "facts": ["LPCMCI"]}
        made_up = {"question": "In the LPCMCI study, what precision was reached overall?", "answer": "0.99", "facts": ["0.99"]}
        return json.dumps(([good, vague, made_up, None] * 5)[:n])

    def test_questions_are_checked_before_they_are_kept(self):
        data = G.generate_set(self.pid, per_doc=4, ask=self._fake_ask)
        facts = [q for q in data["questions"] if q["type"] == "fact"]
        self.assertTrue(facts)
        for q in facts:                                  # only the good question survives
            self.assertEqual(q["facts"], ["0.61", "FCI"])
            self.assertEqual((q["doc"], q["doc_id"]), ("paper.pdf", self.doc_id))
            self.assertEqual(len(q["pages"]), 1)
        refusals = [q for q in data["questions"] if q["type"] == "not_in_docs"]
        self.assertEqual(len(refusals), 2)
        self.assertEqual(G.load_set(self.pid)["questions"], data["questions"])     # saved
        self.assertEqual([q["id"] for q in data["questions"]], [f"q{i}" for i in range(1, len(data["questions"]) + 1)])

    def test_a_failed_model_call_does_not_break_the_set(self):
        data = G.generate_set(self.pid, per_doc=4, ask=mock.Mock(side_effect=RuntimeError("busy")))
        self.assertEqual([q["type"] for q in data["questions"]], ["not_in_docs", "not_in_docs"])

    def test_unsafe_project_name_is_refused(self):
        from app.storage.project_names import InvalidProjectId
        with self.assertRaises(InvalidProjectId):
            G.set_path("../etc")


class RunTests(_Project):
    def setUp(self):
        super().setUp()
        G.save_set(self.pid, {"questions": [
            {"id": "q1", "question": "What recall did FCI reach?", "type": "fact", "doc": "paper.pdf",
             "doc_id": self.doc_id, "pages": [5], "facts": ["0.61"]},
            {"id": "q2", "question": "Something the search misses", "type": "fact", "doc": "paper.pdf",
             "doc_id": self.doc_id, "pages": [9], "facts": ["0.89"]},
            {"id": "q3", "question": "Who won the 2018 FIFA World Cup?", "type": "not_in_docs", "facts": []},
        ]})

    def _search(self, project_id, question):
        if "misses" in question:
            return [{"chunk_id": "x", "doc_id": "other", "page_number": 1, "filename": "o.pdf", "text": "nothing", "score": 1.0}]
        return [{"chunk_id": "a", "doc_id": self.doc_id, "page_number": 2, "filename": "paper.pdf", "text": "x", "score": 3.0},
                {"chunk_id": "b", "doc_id": self.doc_id, "page_number": 5, "filename": "paper.pdf", "text": "FCI reached 0.61", "score": 2.0}]

    def _answer(self, project_id, question):
        if "FIFA" in question:
            return {"answer": "The documents do not cover this.", "citations": [], "confidence": 0.2,
                    "detail": {"verdict": "not_found"}}
        return {"answer": "FCI reached a recall of 0.61 [1].", "confidence": 0.8, "detail": {"verdict": "backed"},
                "citations": [{"doc_id": self.doc_id, "page_number": 5}]}

    def test_search_only(self):
        report = R.run(self.pid, search=self._search, answer=mock.Mock(side_effect=AssertionError("no AI")))
        rows = {r["id"]: r for r in report["results"]}
        self.assertEqual((rows["q1"]["rank"], rows["q1"]["facts_found"]), (2, 1.0))
        self.assertEqual((rows["q2"]["rank"], rows["q2"]["right_doc"]), (None, False))
        self.assertNotIn("rank", rows["q3"])
        s = report["summary"]
        self.assertEqual((s["hit@6"], s["hit@1"], s["mrr"]), (0.5, 0.0, 0.25))
        self.assertFalse(report["with_answers"])
        self.assertEqual(len(R.list_reports(self.pid)), 1)

    def test_with_answers(self):
        report = R.run(self.pid, with_answers=True, search=self._search, answer=self._answer)
        rows = {r["id"]: r for r in report["results"]}
        self.assertEqual((rows["q1"]["correct"], rows["q1"]["cited_right"], rows["q1"]["grounded"]), (1.0, True, True))
        self.assertTrue(rows["q3"]["refused_right"])
        self.assertEqual(report["summary"]["refused_right"], 1.0)

    def test_answers_that_could_not_run_are_not_scored_as_wrong(self):
        calls = []
        def daily_limit(project_id, question):
            calls.append(question)
            raise Exception("Error code: 429 ... requests per day (RPD): Limit 100, Used 100 ...")
        report = R.run(self.pid, with_answers=True, search=self._search, answer=daily_limit)
        self.assertEqual(len(calls), 1)                         # stops asking after the daily limit
        self.assertTrue(all(r["answer_error"] == "AI daily limit reached" for r in report["results"]))
        s = report["summary"]
        self.assertEqual((s["answers_failed"], s["answers_failed_reason"]), (3, "AI daily limit reached"))
        self.assertNotIn("correct", s)                          # no answer score at all, not 0%
        self.assertEqual(s["hit@6"], 0.5)                       # the search scores still stand
        self.assertIn("could not run", R.format_summary(report))

    def test_one_busy_answer_does_not_spoil_the_others(self):
        def flaky(project_id, question):
            if "misses" in question:
                raise Exception("429 rate_limit_exceeded ... tokens per minute")
            return self._answer(project_id, question)
        report = R.run(self.pid, with_answers=True, search=self._search, answer=flaky)
        rows = {r["id"]: r for r in report["results"]}
        self.assertEqual(rows["q2"]["answer_error"], "AI busy (per-minute limit)")
        self.assertEqual(rows["q1"]["correct"], 1.0)
        self.assertEqual((report["summary"]["correct"], report["summary"]["answers_failed"]), (1.0, 1))

    def test_second_run_is_compared_with_the_first(self):
        R.run(self.pid, search=self._search)
        better = lambda p, q: self._search(p, "x")                 # now q2 is not missed... on page 5 only
        report = R.run(self.pid, search=better)
        self.assertIsNotNone(report["previous_at"])
        self.assertIn("hit@6", report["change"])

    def test_a_failing_search_is_recorded_not_fatal(self):
        report = R.run(self.pid, search=mock.Mock(side_effect=RuntimeError("index missing")))
        self.assertTrue(all("error" in r for r in report["results"]))
        self.assertEqual(report["summary"]["hit@6"], 0.0)

    def test_no_questions_is_a_clear_error(self):
        os.remove(G.set_path(self.pid))
        with self.assertRaises(ValueError):
            R.run(self.pid, search=self._search)

    def test_old_reports_are_pruned(self):
        with mock.patch.object(R, "KEEP_REPORTS", 2):
            for _ in range(4):
                R.run(self.pid, search=self._search)
        self.assertEqual(len(R.list_reports(self.pid)), 2)

    def test_endpoints(self):
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app)
        self.assertIsNone(client.get("/eval/report", params={"project_id": self.pid}).json()["latest"])
        R.run(self.pid, search=self._search)
        rep = client.get("/eval/report", params={"project_id": self.pid}).json()
        self.assertEqual(rep["latest"]["summary"]["questions"], 3)
        self.assertNotIn("retrieved", rep["latest"]["results"][0])            # long lists stay on disk
        self.assertEqual(len(client.get("/eval/questions", params={"project_id": self.pid}).json()["questions"]), 3)
        self.assertEqual(client.get("/eval/report", params={"project_id": "../x"}).status_code, 400)
        os.remove(G.set_path(self.pid))
        self.assertEqual(client.post("/eval/run", params={"project_id": self.pid}).status_code, 409)


if __name__ == "__main__":
    unittest.main(argv=["evaluation"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
