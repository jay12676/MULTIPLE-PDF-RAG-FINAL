"""Tests for the contradiction detector's reliability (fake model, real database).

Covers: rate-limit handling, counting failed comparisons, the reviewer vote, never
deleting good results on a failed scan, the scan-status endpoint, and cleanup on delete.

Run inside the backend container (the tests/ folder is not baked into the image):
    docker compose exec -T backend python -W ignore - < tests/test_contradiction_reliability.py
"""
import threading
import unittest
import uuid
from types import SimpleNamespace
from unittest import mock

import groq
import httpx

from app.reasoning import contradiction_graph as cg
from app.api.routes import contradictions as route
from app.storage import models
from app.storage.db import SessionLocal


# ── helpers ─────────────────────────────────────────────────────────────────

def _req():
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def rate_limit(msg):
    return groq.RateLimitError(msg, response=httpx.Response(429, request=_req()), body=None)


def reply(text):
    return SimpleNamespace(content=text)


MINUTE_MSG = "Rate limit reached ... on requests per minute (RPM): Limit 10, Used 10. Please try again in 6s. Need more tokens?"
DAILY_MSG = "Rate limit reached ... on requests per day (RPD): Limit 100, Used 100, Requested 1. Please try again in 14m24s."


def _no_sleep():
    return mock.patch.multiple(cg.time, sleep=mock.DEFAULT), mock.patch.object(cg.random, "uniform", return_value=0.0)


class Quiet(unittest.TestCase):
    """Never actually sleep."""
    def setUp(self):
        self._sleep = mock.patch.object(cg.time, "sleep")
        self.sleep = self._sleep.start()
        self._rand = mock.patch.object(cg.random, "uniform", return_value=0.0)
        self._rand.start()

    def tearDown(self):
        self._sleep.stop()
        self._rand.stop()


# ── parsing the service's messages ──────────────────────────────────────────

class RetryAfterTests(unittest.TestCase):
    def test_durations(self):
        f = cg._retry_after_seconds
        self.assertEqual(f("Please try again in 14m24s."), 864)
        self.assertEqual(f("Please try again in 6s. Need more tokens?"), 6)
        self.assertEqual(f("try again in 1h2m3.5s"), 3723.5)
        self.assertAlmostEqual(f("try again in 350ms"), 0.35)
        self.assertEqual(f("try again in 2m"), 120)

    def test_absent(self):
        self.assertIsNone(cg._retry_after_seconds("something else"))
        self.assertIsNone(cg._retry_after_seconds(""))
        self.assertIsNone(cg._retry_after_seconds(None))

    def test_daily_vs_minute(self):
        self.assertTrue(cg._is_daily_limit(DAILY_MSG))
        self.assertFalse(cg._is_daily_limit(MINUTE_MSG))


# ── one model call ──────────────────────────────────────────────────────────

class AskTests(Quiet):
    def _ask(self, side_effect):
        with mock.patch.object(cg, "_llm") as llm:
            llm.invoke.side_effect = side_effect
            try:
                return cg._ask("sys", "prompt"), llm.invoke.call_count
            except Exception as e:           # report the error and how many calls were made
                return e, llm.invoke.call_count

    def test_plain_success(self):
        out, calls = self._ask([reply('{"verdict": "yes"}')])
        self.assertEqual((out, calls), ({"verdict": "yes"}, 1))

    def test_per_minute_limit_waits_the_requested_time_then_succeeds(self):
        out, calls = self._ask([rate_limit(MINUTE_MSG), reply('{"a": 1}')])
        self.assertEqual((out, calls), ({"a": 1}, 2))
        self.sleep.assert_called_once()
        self.assertAlmostEqual(self.sleep.call_args[0][0], 6.0)

    def test_daily_limit_stops_at_once_without_waiting(self):
        out, calls = self._ask([rate_limit(DAILY_MSG), reply('{"a": 1}')])
        self.assertIsInstance(out, cg.AIBusy)
        self.assertTrue(out.daily)
        self.assertEqual(calls, 1)
        self.sleep.assert_not_called()

    def test_a_very_long_wait_is_treated_as_saturated(self):
        out, calls = self._ask([rate_limit("on requests per minute. Please try again in 5m"), reply("{}")])
        self.assertIsInstance(out, cg.AIBusy)
        self.assertFalse(out.daily)
        self.assertEqual(calls, 1)

    def test_a_limit_that_never_clears_gives_up_when_the_time_budget_is_spent(self):
        with mock.patch.object(cg, "MAX_TOTAL_WAIT", 20):
            out, calls = self._ask([rate_limit(MINUTE_MSG)] * 50)       # 6 s each: waits 6, 12, 18, then 24 > 20
        self.assertIsInstance(out, cg.AIBusy)
        self.assertEqual(calls, 4)

    def test_a_shared_per_minute_limit_is_waited_out_past_the_old_attempt_cap(self):
        # many threads share one allowance, so more than ASK_ATTEMPTS refusals in a row is normal
        out, calls = self._ask([rate_limit(MINUTE_MSG)] * 8 + [reply('{"ok": 1}')])
        self.assertEqual((out, calls), ({"ok": 1}, 9))
        self.assertGreater(calls, cg.ASK_ATTEMPTS)

    def test_a_limit_with_no_stated_wait_backs_off(self):
        out, calls = self._ask([rate_limit("rate_limit_exceeded"), rate_limit("rate_limit_exceeded"), reply('{"ok": 1}')])
        self.assertEqual((out, calls), ({"ok": 1}, 3))
        self.assertEqual([c[0][0] for c in self.sleep.call_args_list], [2.0, 4.0])

    def test_brief_outage_is_retried(self):
        out, calls = self._ask([groq.APIConnectionError(request=_req()), reply('{"ok": true}')])
        self.assertEqual((out, calls), ({"ok": True}, 2))

    def test_other_errors_are_not_swallowed(self):
        out, calls = self._ask([ValueError("bad request")])
        self.assertIsInstance(out, ValueError)
        self.assertEqual(calls, 1)

    def test_unreadable_answer_is_asked_again_once(self):
        out, calls = self._ask([reply("I think so"), reply('{"verdict": "no"}')])
        self.assertEqual((out, calls), ({"verdict": "no"}, 2))

    def test_unreadable_twice_raises_instead_of_returning_empty(self):
        out, calls = self._ask([reply("hmm"), reply("still no json")])
        self.assertIsInstance(out, cg.UnreadableAnswer)
        self.assertEqual(calls, 2)


# ── the reviewer vote ───────────────────────────────────────────────────────

class ReviewTests(Quiet):
    def _review(self, verdicts):
        answers = [{"verdict": v} for v in verdicts]
        with mock.patch.object(cg, "_ask", side_effect=answers) as ask:
            result = cg._review("A.pdf", "B.pdf", "qa", "qb", "why", "FULL PASSAGE A", "FULL PASSAGE B")
            return result, ask.call_count, ask

    def test_two_matching_answers_decide_with_two_calls(self):
        self.assertEqual(self._review(["yes", "yes", "no"])[:2], (True, 2))
        self.assertEqual(self._review(["no", "no", "yes"])[:2], (False, 2))

    def test_a_split_is_settled_by_the_third_answer(self):
        self.assertEqual(self._review(["yes", "no", "yes"])[:2], (True, 3))
        self.assertEqual(self._review(["no", "yes", "no"])[:2], (False, 3))
        self.assertEqual(self._review(["yes", "no", "no"])[:2], (False, 3))
        self.assertEqual(self._review(["no", "yes", "yes"])[:2], (True, 3))

    def test_the_reviewer_sees_the_full_passages(self):
        _, _, ask = self._review(["yes", "yes"])
        prompt = ask.call_args[0][1]
        self.assertIn("FULL PASSAGE A", prompt)
        self.assertIn("FULL PASSAGE B", prompt)

    def test_odd_answers_count_as_no(self):
        self.assertEqual(self._review(["maybe", "", "yes"])[:2], (False, 2))

    def test_a_busy_service_propagates(self):
        with mock.patch.object(cg, "_ask", side_effect=cg.AIBusy("limit", daily=True)):
            with self.assertRaises(cg.AIBusy):
                cg._review("A", "B", "qa", "qb", "why", "a", "b")


# ── one comparison ──────────────────────────────────────────────────────────

SEED = {"chunk_id": "c1", "text": "The safe upper intake is 10,000 IU per day for adults.", "page": 4}
MATCH = {"text": "The safe upper intake is 4,000 IU per day for adults.", "page": 5, "score": 3.0}
VERDICT = {"contradiction": True, "topic": "Upper intake", "confidence": 0.9,
           "quote_a": "The safe upper intake is 10,000 IU per day for adults.",
           "quote_b": "The safe upper intake is 4,000 IU per day for adults.",
           "explanation": "different limits"}


class CheckPairTests(Quiet):
    def _check(self, match=MATCH, ask=None, review=True, stop=None, ask_effect=None):
        with mock.patch.object(cg, "_best_counterpart", return_value=match), \
             mock.patch.object(cg, "_ask", side_effect=ask_effect, return_value=ask) as a, \
             mock.patch.object(cg, "_review", return_value=review) as r:
            out = cg._check_pair("p", {"filename": "A.pdf"}, {"filename": "B.pdf"}, SEED, "docB", stop)
            return out, a, r

    def test_confirmed_contradiction_is_found(self):
        out, _, _ = self._check(ask=VERDICT)
        self.assertFalse(out["failed"])
        self.assertEqual(out["found"]["topic"], "Upper intake")
        self.assertIn("[p. 4]", out["found"]["text_a"])
        self.assertIn("[p. 5]", out["found"]["text_b"])

    def test_no_counterpart_is_not_a_failure(self):
        out, _, _ = self._check(match=None)
        self.assertEqual(out, {"found": None, "failed": False, "reason": ""})

    def test_judge_says_no_is_not_a_failure(self):
        out, _, _ = self._check(ask={"contradiction": False})
        self.assertEqual(out, {"found": None, "failed": False, "reason": ""})

    def test_reviewer_says_no_is_not_a_failure(self):
        out, _, _ = self._check(ask=VERDICT, review=False)
        self.assertEqual(out, {"found": None, "failed": False, "reason": ""})

    def test_made_up_quote_or_low_confidence_is_dropped_quietly(self):
        out, _, r = self._check(ask={**VERDICT, "quote_a": "A sentence that is not in the passage at all."})
        self.assertFalse(out["failed"]); self.assertIsNone(out["found"]); r.assert_not_called()
        out, _, r = self._check(ask={**VERDICT, "confidence": 0.3})
        self.assertFalse(out["failed"]); self.assertIsNone(out["found"]); r.assert_not_called()

    def test_busy_service_is_a_failure_not_an_all_clear(self):
        stop = threading.Event()
        out, _, _ = self._check(ask_effect=cg.AIBusy("limit", daily=True), stop=stop)
        self.assertEqual((out["found"], out["failed"], out["reason"]), (None, True, "rate_limit_daily"))
        self.assertTrue(stop.is_set())

    def test_minute_limit_reason(self):
        out, _, _ = self._check(ask_effect=cg.AIBusy("limit", daily=False))
        self.assertEqual(out["reason"], "rate_limit")

    def test_unexpected_error_is_a_failure(self):
        out, _, _ = self._check(ask_effect=RuntimeError("boom"))
        self.assertEqual((out["failed"], out["reason"]), (True, "error"))

    def test_unreadable_answer_is_a_failure(self):
        out, _, _ = self._check(ask_effect=cg.UnreadableAnswer("x"))
        self.assertEqual((out["failed"], out["reason"]), (True, "error"))

    def test_once_stopped_nothing_else_is_asked(self):
        stop = threading.Event(); stop.set()
        out, ask, _ = self._check(ask=VERDICT, stop=stop)
        self.assertEqual((out["failed"], out["reason"]), (True, "skipped"))
        ask.assert_not_called()


# ── a whole scan ────────────────────────────────────────────────────────────

def _state(n_seeds=4):
    seeds = [dict(SEED, chunk_id=f"c{i}") for i in range(n_seeds)]
    return {"project_id": "p", "contradictions": [], "scan": {}, "doc_chunks": {
        "dA": {"filename": "A.pdf", "seeds": seeds, "n_chunks": 5},
        "dB": {"filename": "B.pdf", "seeds": seeds, "n_chunks": 9},
    }}


def _fake_checks(outcomes):
    it = iter(outcomes)
    lock = threading.Lock()
    def fake(*args, **kwargs):
        with lock:
            return next(it)
    return fake


OK_NONE = {"found": None, "failed": False, "reason": ""}
def _hit(topic): return {"found": {"topic": topic, "text_a": "a", "text_b": "b", "explanation": "e", "confidence": 0.9},
                         "failed": False, "reason": ""}
def _fail(reason): return {"found": None, "failed": True, "reason": reason}


class ComparePairsTests(unittest.TestCase):
    def _run(self, outcomes, n=None):
        with mock.patch.object(cg, "_check_pair", side_effect=_fake_checks(outcomes)):
            return cg.compare_pairs(_state(n or len(outcomes)))

    def test_clean_scan_is_complete(self):
        out = self._run([OK_NONE, _hit("Dose"), OK_NONE, OK_NONE])
        self.assertEqual(out["scan"], {"checks_total": 4, "checks_failed": 0, "reason": ""})
        self.assertEqual([c["topic"] for c in out["contradictions"]], ["Dose"])
        self.assertEqual((out["contradictions"][0]["doc_id_1"], out["contradictions"][0]["doc_id_2"]), ("dA", "dB"))

    def test_failures_are_counted_not_hidden(self):
        out = self._run([OK_NONE, _fail("rate_limit"), _fail("rate_limit"), _hit("Dose")])
        self.assertEqual(out["scan"], {"checks_total": 4, "checks_failed": 2, "reason": "rate_limit"})
        self.assertEqual(len(out["contradictions"]), 1)          # what was found is still kept

    def test_every_check_failing_is_reported_as_such_not_as_zero_found(self):
        out = self._run([_fail("rate_limit_daily")] * 4)
        self.assertEqual(out["scan"]["checks_failed"], 4)
        self.assertEqual(out["scan"]["reason"], "rate_limit_daily")
        self.assertEqual(out["contradictions"], [])

    def test_most_useful_reason_wins(self):
        self.assertEqual(self._run([_fail("error"), _fail("rate_limit"), OK_NONE, OK_NONE])["scan"]["reason"], "rate_limit")
        self.assertEqual(self._run([_fail("error"), _fail("rate_limit_daily"), _fail("rate_limit"), OK_NONE])["scan"]["reason"], "rate_limit_daily")
        self.assertEqual(self._run([_fail("error"), OK_NONE, OK_NONE, OK_NONE])["scan"]["reason"], "error")

    def test_same_topic_twice_is_listed_once(self):
        out = self._run([_hit("Dose"), _hit("dose"), OK_NONE, OK_NONE])
        self.assertEqual(len(out["contradictions"]), 1)


class ShortlistTests(unittest.TestCase):
    """Many passages are matched locally; only the best-matched few go to the AI judge."""

    def _seeds(self, n):
        return [{"chunk_id": f"s{i}", "text": f"seed passage {i}", "page": i} for i in range(n)]

    def _run(self, seeds, matches):
        def fake(project_id, text, other_id, allowed=None):
            m = matches(int(text.split()[-1]))
            if isinstance(m, Exception):
                raise m
            return m
        with mock.patch.object(cg, "_doc_chunk_ids", return_value={"x"}), \
             mock.patch.object(cg, "_best_counterpart", side_effect=fake):
            return cg._shortlist("p", seeds, "dB")

    def test_few_seeds_are_all_checked_without_matching(self):
        seeds = self._seeds(cg.SEEDS_PER_PAIR)
        with mock.patch.object(cg, "_best_counterpart") as bc:
            out = cg._shortlist("p", seeds, "dB")
        self.assertEqual(out["seeds"], seeds); bc.assert_not_called()

    def test_best_matched_passages_are_chosen(self):
        n = cg.SEEDS_PER_PAIR * 5
        out = self._run(self._seeds(n), lambda i: {"chunk_id": f"m{i}", "text": "t", "page": 1, "score": float(i)})
        self.assertEqual(len(out["seeds"]), cg.SEEDS_PER_PAIR)
        self.assertEqual([s["chunk_id"] for s in out["seeds"]], [f"s{i}" for i in range(n - 1, n - 1 - cg.SEEDS_PER_PAIR, -1)])
        self.assertTrue(all("match" in s for s in out["seeds"]))           # the AI check reuses the match
        self.assertEqual((out["failed"], out["looked_at"]), (0, n))

    def test_passages_without_a_real_counterpart_are_dropped(self):
        out = self._run(self._seeds(20), lambda i: None if i % 2 else
                        {"chunk_id": f"m{i}", "text": "t", "page": 1, "score": 1.0})
        self.assertTrue(all(int(s["chunk_id"][1:]) % 2 == 0 for s in out["seeds"]))

    def test_same_counterpart_is_checked_once(self):
        out = self._run(self._seeds(20), lambda i: {"chunk_id": "same", "text": "t", "page": 1, "score": float(i)})
        self.assertEqual([s["chunk_id"] for s in out["seeds"]], ["s19"])

    def test_passages_that_both_state_numbers_get_a_small_bonus(self):
        seeds = self._seeds(20)
        seeds[3]["text"] = "the limit is 4000 IU 3"
        def m(i):
            return {"chunk_id": f"m{i}", "text": "the limit is 10000 IU" if i == 3 else "words",
                    "page": 1, "score": 1.0 if i == 3 else 0.9}
        out = self._run(seeds, m)
        self.assertEqual(out["seeds"][0]["chunk_id"], "s3")

    def test_matching_errors_are_counted(self):
        out = self._run(self._seeds(20), lambda i: RuntimeError("boom") if i < 3 else
                        {"chunk_id": f"m{i}", "text": "t", "page": 1, "score": 1.0})
        self.assertEqual(out["failed"], 3)

    def test_check_pair_reuses_the_shortlist_match(self):
        seed = dict(SEED, match=MATCH)
        with mock.patch.object(cg, "_best_counterpart") as bc, \
             mock.patch.object(cg, "_ask", return_value=VERDICT), \
             mock.patch.object(cg, "_review", return_value=True):
            out = cg._check_pair("p", {"filename": "A.pdf"}, {"filename": "B.pdf"}, seed, "docB")
        bc.assert_not_called()
        self.assertEqual(out["found"]["topic"], "Upper intake")

    def test_matching_errors_make_the_scan_incomplete(self):
        with mock.patch.object(cg, "_shortlist", return_value={"seeds": [], "failed": 2, "looked_at": 40}):
            out = cg.compare_pairs(_state(4))
        self.assertEqual(out["scan"], {"checks_total": 2, "checks_failed": 2, "reason": "error"})


# ── saving, status and cleanup (real database) ──────────────────────────────

def _item(doc1, doc2, topic, qa=None, qb=None):
    """A result; each topic gets its own quotes, as real findings do."""
    return {"topic": topic, "doc_id_1": doc1, "doc_id_2": doc2,
            "text_a": qa or f"first document says {topic} [p. 1]",
            "text_b": qb or f"second document says {topic} [p. 2]",
            "explanation": "e", "confidence": 0.9}


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.pid = f"test-contra-{uuid.uuid4().hex[:8]}"
        db = SessionLocal()
        self.a = models.Document(project_id=self.pid, filename="A.pdf", status="indexed")
        self.b = models.Document(project_id=self.pid, filename="B.pdf", status="indexed")
        db.add_all([self.a, self.b]); db.commit()
        self.a_id, self.b_id = self.a.doc_id, self.b.doc_id
        db.close()

    def tearDown(self):
        db = SessionLocal()
        for model in (models.Contradiction, models.ContradictionScan, models.Document):
            db.query(model).filter_by(project_id=self.pid).delete()
        db.commit(); db.close()
        import shutil, os
        shutil.rmtree(os.path.join("data", "indexes", self.pid), ignore_errors=True)

    def _save(self, found, total=4, failed=0, reason=""):
        cg.save_contradictions({"project_id": self.pid, "doc_chunks": {}, "contradictions": found,
                                "scan": {"checks_total": total, "checks_failed": failed, "reason": reason}})

    def _topics(self):
        return sorted(c["topic"] for c in route.get_contradictions(self.pid))

    def test_a_complete_scan_replaces_the_old_results(self):
        self._save([_item(self.a_id, self.b_id, "Old topic")])
        self._save([_item(self.a_id, self.b_id, "New topic")])
        self.assertEqual(self._topics(), ["New topic"])

    def test_a_complete_scan_that_finds_nothing_clears_the_list(self):
        self._save([_item(self.a_id, self.b_id, "Old topic")])
        self._save([])
        self.assertEqual(self._topics(), [])

    def test_an_incomplete_scan_never_deletes_good_results(self):
        self._save([_item(self.a_id, self.b_id, "Dose"), _item(self.a_id, self.b_id, "D2 vs D3")])
        self._save([], total=4, failed=4, reason="rate_limit_daily")        # service refused everything
        self.assertEqual(self._topics(), ["D2 vs D3", "Dose"])

    def test_the_same_finding_worded_differently_is_not_stored_twice(self):
        # the real bug: "hip fracture risk" and "vitamin D hip fracture risk" are the same finding
        qa, qb = "Supplements reduce hip fractures in adults over 65. [p. 3]", "Supplements did not reduce hip fractures. [p. 3]"
        self._save([_item(self.a_id, self.b_id, "hip fracture risk", qa, qb)])
        # a later scan words the topic differently and lists the documents the other way round
        again = _item(self.b_id, self.a_id, "vitamin D hip fracture risk", qb, qa)
        self._save([again], total=4, failed=1, reason="rate_limit")
        self.assertEqual(self._topics(), ["hip fracture risk"])

    def test_different_findings_between_the_same_documents_are_both_kept(self):
        self._save([_item(self.a_id, self.b_id, "Dose")])
        self._save([_item(self.a_id, self.b_id, "Fractures")], total=4, failed=1, reason="rate_limit")
        self.assertEqual(self._topics(), ["Dose", "Fractures"])

    def test_an_incomplete_scan_still_adds_new_finds_without_duplicates(self):
        self._save([_item(self.a_id, self.b_id, "Dose")])
        self._save([_item(self.b_id, self.a_id, "dose"), _item(self.a_id, self.b_id, "Fractures")],
                   total=4, failed=1, reason="rate_limit")
        self.assertEqual(self._topics(), ["Dose", "Fractures"])

    def test_status_reports_complete_and_incomplete(self):
        self.assertEqual(route.get_contradiction_status(self.pid)["scanned"], False)
        self._save([_item(self.a_id, self.b_id, "Dose")], total=8, failed=0)
        s = route.get_contradiction_status(self.pid)
        self.assertEqual((s["scanned"], s["complete"], s["checks_total"], s["checks_failed"], s["found"]),
                         (True, True, 8, 0, 1))
        self._save([], total=8, failed=5, reason="rate_limit_daily")
        s = route.get_contradiction_status(self.pid)
        self.assertEqual((s["complete"], s["checks_failed"], s["reason"], s["found"]),
                         (False, 5, "rate_limit_daily", 1))              # the earlier result is still there
        self.assertTrue(s["scanned_at"])

    def test_status_is_per_project(self):
        self._save([], total=3, failed=3, reason="error")
        self.assertEqual(route.get_contradiction_status("some-other-project")["scanned"], False)

    def test_results_of_a_deleted_document_are_hidden_and_purged(self):
        self._save([_item(self.a_id, self.b_id, "Dose")])
        db = SessionLocal()
        db.query(models.Document).filter_by(doc_id=self.b_id).delete()       # an old-style delete left the row behind
        db.commit(); db.close()
        self.assertEqual(route.get_contradictions(self.pid), [])
        db = SessionLocal()
        self.assertEqual(db.query(models.Contradiction).filter_by(project_id=self.pid).count(), 0)
        db.close()

    def test_deleting_a_document_removes_its_contradictions(self):
        from app.api.routes import documents
        self._save([_item(self.a_id, self.b_id, "Dose"), _item(self.b_id, self.a_id, "Other")])
        self.assertEqual(documents.delete_document(self.b_id)["status"], "deleted")
        db = SessionLocal()
        self.assertEqual(db.query(models.Contradiction).filter_by(project_id=self.pid).count(), 0)
        self.assertEqual(db.query(models.Document).filter_by(doc_id=self.a_id).count(), 1)   # the other document stays
        db.close()


if __name__ == "__main__":
    unittest.main(argv=["contra"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
