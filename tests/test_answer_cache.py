"""
Tests for instant answers to repeated questions (app/memory/answer_cache.py and POST /query).

Run inside the backend container (needs Redis):
    docker compose exec -T backend python -W ignore - < tests/test_answer_cache.py

The AI is faked; every test uses its own project, so nothing real is touched.
"""
import json
import unittest
import uuid
from unittest import mock

from app.config import settings
from app.memory import answer_cache as AC


def _events(response) -> list:
    out = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            body = line[6:]
            out.append("[DONE]" if body == "[DONE]" else json.loads(body))
    return out


class RuleTests(unittest.TestCase):

    def test_same_question_written_differently(self):
        self.assertEqual(AC.normalize("  What is on PAGE 1 ?"), AC.normalize("what is on page 1"))
        self.assertNotEqual(AC.normalize("What is on page 1?"), AC.normalize("What is on page 2?"))

    def test_same_question_in_other_words(self):
        same = [("Explain LPCMCI", "What is LPCMCI?"), ("Tell me about LPCMCI", "Can you describe LPCMCI please"),
                ("Explain slide 10", "What is slide 10 about?"),
                ("What does the chart on page 5 show?", "Explain the chart on page 5"),
                ("Which charts are in the deck?", "Which chart is in the deck")]
        for a, b in same:
            self.assertEqual(AC.signature(a), AC.signature(b), (a, b))
            self.assertEqual(AC.key("p", a, None, "f"), AC.key("p", b, None, "f"))

    def test_different_questions_stay_different(self):
        different = [("What are the advantages of LPCMCI?", "What are the disadvantages of LPCMCI?"),
                     ("Does A cause B?", "Does B cause A?"),
                     ("How does PCMCI work?", "Why does PCMCI work?"),
                     ("Explain slide 10", "Explain slide 11"),
                     ("Explain LPCMCI briefly", "Explain LPCMCI in detail"),
                     ("What is not covered in chapter 2?", "What is covered in chapter 2?"),
                     ("Compare Pearl and LPCMCI", "Compare Pearl or LPCMCI"),
                     ("What does Pearl say about confounders?", "What does Pearl's book say about confounding?")]
        for a, b in different:
            self.assertNotEqual(AC.signature(a), AC.signature(b), (a, b))

    def test_question_of_only_wording_words_falls_back_to_the_text(self):
        self.assertEqual(AC.signature("Please explain?"), AC.normalize("Please explain?"))
        self.assertNotEqual(AC.signature("Please explain"), AC.signature("Please describe"))

    def test_follow_ups_are_never_answered_from_the_cache(self):
        history = [{"role": "user", "content": "What is LPCMCI?"}, {"role": "assistant", "content": "A method."}]
        self.assertTrue(AC.can_use("What is LPCMCI?", []))
        self.assertTrue(AC.can_use("What does Pearl say about confounders?", history))
        self.assertFalse(AC.can_use("Why?", history))
        self.assertFalse(AC.can_use("Explain that more simply", history))
        self.assertFalse(AC.can_use("", []))

    def test_switched_off(self):
        with mock.patch.object(settings, "ANSWER_CACHE", False):
            self.assertFalse(AC.can_use("What is LPCMCI?", []))
            self.assertIsNone(AC.get("answer:x:y"))

    def test_only_good_answers_are_kept(self):
        cites = [{"number": 1}]
        self.assertTrue(AC.worth_keeping("A [1].", cites, 0.8, {"verdict": "supported"}))
        self.assertFalse(AC.worth_keeping("A [1].", cites, 0.3, {}))                  # low confidence
        self.assertFalse(AC.worth_keeping("A.", [], 0.9, {}))                          # no sources
        self.assertFalse(AC.worth_keeping("A [1].", cites, 0.9, {"verdict": "unsupported"}))
        self.assertFalse(AC.worth_keeping("⚠️ **The AI could not answer.**", cites, 0.9, {}))
        self.assertFalse(AC.worth_keeping("  ", cites, 0.9, {}))

    def test_key_depends_on_documents_scope_and_content(self):
        base = AC.key("p", "What is X?", None, "fp1")
        self.assertEqual(base, AC.key("p", "what is x", [], "fp1"))
        self.assertNotEqual(base, AC.key("p", "What is X?", None, "fp2"))           # documents changed
        self.assertNotEqual(base, AC.key("p", "What is X?", ["d1"], "fp1"))         # other PDFs ticked
        self.assertNotEqual(base, AC.key("q", "What is X?", None, "fp1"))           # other project
        self.assertEqual(AC.key("p", "q", ["b", "a"], "f"), AC.key("p", "q", ["a", "b"], "f"))

    def test_redis_down_means_no_instant_answer_not_an_error(self):
        with mock.patch.object(AC, "_redis", side_effect=ConnectionError("down")):
            self.assertIsNone(AC.get("answer:p:k"))
            self.assertFalse(AC.put("answer:p:k", {"final_answer": "A [1]", "citations": [{"n": 1}],
                                                  "confidence": 0.9}))


class _Project(unittest.TestCase):
    """A project with two documents and a few stored passages (no files, no indexes needed)."""

    def setUp(self):
        from app.storage import models
        from app.storage.db import SessionLocal
        self.models, self.SessionLocal = models, SessionLocal
        self.pid = f"cache-{uuid.uuid4().hex[:8]}"
        self.d1, self.d2 = str(uuid.uuid4()), str(uuid.uuid4())
        db = SessionLocal()
        for d in (self.d1, self.d2):
            db.add(models.Document(doc_id=d, project_id=self.pid, filename=f"{d[:4]}.pdf",
                                   file_path="/nowhere.pdf", status="indexed"))
            self._add_chunk(db, d)
        db.commit(); db.close()

    def _add_chunk(self, db, doc_id):
        db.add(self.models.Chunk(chunk_id=str(uuid.uuid4()), doc_id=doc_id, project_id=self.pid,
                                 page_number=1, level=3, section="main", text="Some text here.",
                                 word_count=3))

    def tearDown(self):
        AC.clear_project(self.pid)
        db = self.SessionLocal()
        db.query(self.models.ChatMessage).filter(self.models.ChatMessage.session_id.like(f"{self.pid}%")).delete(
            synchronize_session=False)
        db.query(self.models.ChatSession).filter_by(project_id=self.pid).delete()
        db.query(self.models.AuditLog).filter_by(project_id=self.pid).delete()
        db.query(self.models.Chunk).filter_by(project_id=self.pid).delete()
        db.query(self.models.Document).filter_by(project_id=self.pid).delete()
        db.commit(); db.close()


class FingerprintTests(_Project):

    def test_changes_when_a_passage_is_added_or_removed(self):
        before = AC.fingerprint(self.pid, None)
        self.assertTrue(before)
        db = self.SessionLocal(); self._add_chunk(db, self.d1); db.commit(); db.close()
        self.assertNotEqual(AC.fingerprint(self.pid, None), before)

    def test_only_the_ticked_documents_count(self):
        only_d2 = AC.fingerprint(self.pid, [self.d2])
        db = self.SessionLocal(); self._add_chunk(db, self.d1); db.commit(); db.close()
        self.assertEqual(AC.fingerprint(self.pid, [self.d2]), only_d2)            # d1 changed, not d2

    def test_empty_project_has_no_fingerprint(self):
        self.assertEqual(AC.fingerprint("no-such-project-xyz", None), "")

    def test_keep_and_get_round_trip(self):
        k = AC.key(self.pid, "What is X?", None, AC.fingerprint(self.pid, None))
        result = {"final_answer": "X is Y [1].", "citations": [{"number": 1, "chunk_id": "c"}],
                  "confidence": 0.8, "confidence_detail": {"verdict": "supported"},
                  "follow_up_questions": ["Why?"], "scope_names": ["a.pdf"]}
        self.assertTrue(AC.put(k, result))
        entry = AC.get(k)
        self.assertEqual(entry["answer"], "X is Y [1].")
        self.assertEqual(entry["scope_names"], ["a.pdf"])
        self.assertEqual(AC.clear_project(self.pid), 1)
        self.assertIsNone(AC.get(k))


class QueryRouteTests(_Project):
    """POST /query twice: the second time comes from the saved answer, with no AI call."""

    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient
        from app.api.routes import query as q
        from app.main import app
        self.q, self.client = q, TestClient(app)
        self.calls = 0
        self.answer, self.confidence, self.cites = "X is Y [1].", 0.8, [{"number": 1, "chunk_id": "c1"}]

        def fake_stream(state):
            self.calls += 1
            yield "token", self.answer

        def fake_format(state):
            return {**state, "citations": self.cites, "confidence": self.confidence,
                    "confidence_detail": {"verdict": "supported"}, "follow_up_questions": ["Why?"]}

        for target, value in (("stream_answer", fake_stream), ("formatter_node", fake_format)):
            p = mock.patch.object(q, target, value); p.start(); self.addCleanup(p.stop)
        p = mock.patch.object(q, "prepare_chain"); chain = p.start(); self.addCleanup(p.stop)
        chain.invoke.side_effect = lambda s: {**s, "scope_names": ["a.pdf"], "retrieved_chunks": []}

    def ask(self, question="What is X?", session=None, **extra):
        body = {"question": question, "project_id": self.pid,
                "session_id": session or f"{self.pid}-{uuid.uuid4().hex[:6]}", **extra}
        with self.client.stream("POST", "/query", json=body) as r:
            return _events(r)

    @staticmethod
    def meta(events):
        return [e for e in events if isinstance(e, dict) and e["type"] == "metadata"][-1]

    @staticmethod
    def text(events):
        return "".join(e["content"] for e in events if isinstance(e, dict) and e["type"] == "token")

    def test_second_time_is_instant_and_identical(self):
        first = self.ask()
        second = self.ask("  Explain X please ")                           # other words, same question
        self.assertEqual(self.calls, 1)                                    # no second AI call
        self.assertEqual(self.text(second), self.text(first))
        self.assertTrue(self.meta(second)["cached"])
        self.assertNotIn("cached", self.meta(first))
        self.assertEqual(self.meta(second)["citations"], self.cites)
        self.assertEqual(second[-1], "[DONE]")

    def test_saved_answer_goes_into_the_chat_and_follow_up_memory(self):
        from app.memory import chat_store
        from app.memory.session_manager import session_manager
        self.ask()
        sid = f"{self.pid}-again"
        self.ask(session=sid)
        chat = chat_store.get_chat(sid)
        self.assertEqual([m["role"] for m in chat["messages"]], ["user", "assistant"])
        self.assertTrue(chat["messages"][1]["meta"]["cached"])
        self.assertEqual(chat["messages"][1]["scope"], ["a.pdf"])
        self.assertEqual(session_manager.get_history(sid)[-1]["content"], "X is Y [1].")
        session_manager.clear(sid)

    def test_fresh_asks_the_ai_again_and_replaces_the_saved_answer(self):
        self.ask()
        self.answer = "X is Z [1]."
        fresh = self.ask(fresh=True)
        self.assertEqual(self.calls, 2)
        self.assertNotIn("cached", self.meta(fresh))
        self.assertEqual(self.text(self.ask()), "X is Z [1].")              # the new one is kept

    def test_new_documents_mean_a_new_answer(self):
        self.ask()
        db = self.SessionLocal(); self._add_chunk(db, self.d1); db.commit(); db.close()
        self.ask()
        self.assertEqual(self.calls, 2)

    def test_other_ticked_pdfs_mean_a_new_answer(self):
        self.ask()
        self.ask(doc_ids=[self.d1])
        self.assertEqual(self.calls, 2)

    def test_weak_answers_are_not_saved(self):
        self.confidence = 0.2
        self.ask(); self.ask()
        self.assertEqual(self.calls, 2)

    def test_a_follow_up_in_a_conversation_is_not_answered_from_the_cache(self):
        sid = f"{self.pid}-conv"
        self.ask("Why?")                                   # a first message: no history, saved
        self.ask("What is X?", session=sid)
        before = self.calls
        self.ask("Why?", session=sid)                      # now it leans on the conversation
        self.assertEqual(self.calls, before + 1)
        from app.memory.session_manager import session_manager
        session_manager.clear(sid)

    def test_non_streaming_request_uses_it_too(self):
        self.ask()
        r = self.client.post("/query", json={"question": "What is X?", "project_id": self.pid,
                                             "session_id": f"{self.pid}-json", "stream": False}).json()
        self.assertTrue(r["cached"])
        self.assertEqual(r["answer"], "X is Y [1].")
        self.assertEqual(self.calls, 1)

    def test_audit_log_says_it_was_a_saved_answer(self):
        self.ask(); self.ask()
        db = self.SessionLocal()
        versions = sorted(a.model_version for a in db.query(self.models.AuditLog).filter_by(project_id=self.pid))
        db.close()
        self.assertEqual(versions, sorted([settings.GROQ_MODEL, "saved answer"]))


if __name__ == "__main__":
    unittest.main()
