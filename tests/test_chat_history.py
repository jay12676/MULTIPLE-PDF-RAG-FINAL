"""
Tests for the permanent chat history ("Past chats").

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_chat_history.py
Every test uses throwaway project / session ids and deletes what it created.
"""
import threading
import unittest
import uuid
from unittest import mock

from fastapi.testclient import TestClient

from app.main import app
from app.memory import chat_store
from app.api.routes import query as q


class _Case(unittest.TestCase):
    def setUp(self):
        self.pid = f"chat-{uuid.uuid4().hex[:8]}"
        self.other = f"chat-{uuid.uuid4().hex[:8]}"
        self.sids = []

    def sid(self):
        s = f"sess-{uuid.uuid4().hex[:10]}"
        self.sids.append(s)
        return s

    def tearDown(self):
        for s in self.sids:
            chat_store.delete_chat(s)


class StoreTests(_Case):
    def test_save_and_reopen_with_sources_and_scope(self):
        s = self.sid()
        meta = {"citations": [{"number": 1, "filename": "a.pdf"}], "confidence": 0.81,
                "confidence_detail": {"claims": 2, "backed": 2}, "follow_up_questions": ["next?"]}
        chat_store.save_turn(self.pid, s, "What is PDF1 about?", "It is about fraud [1].", meta, ["a.pdf", "b.pdf"])
        chat = chat_store.get_chat(s)
        self.assertEqual(chat["title"], "What is PDF1 about?")
        self.assertEqual(chat["project_id"], self.pid)
        user, bot = chat["messages"]
        self.assertEqual(user, {"role": "user", "content": "What is PDF1 about?"})
        self.assertEqual(bot["meta"], meta)
        self.assertEqual(bot["scope"], ["a.pdf", "b.pdf"])

    def test_turns_stay_in_order_and_title_is_the_first_question(self):
        s = self.sid()
        for i in range(3):
            chat_store.save_turn(self.pid, s, f"question {i}", f"answer {i}")
        msgs = chat_store.get_chat(s)["messages"]
        self.assertEqual([m["content"] for m in msgs],
                         ["question 0", "answer 0", "question 1", "answer 1", "question 2", "answer 2"])
        self.assertEqual(chat_store.get_chat(s)["title"], "question 0")

    def test_concurrent_turns_get_distinct_positions(self):
        s = self.sid()
        threads = [threading.Thread(target=chat_store.save_turn, args=(self.pid, s, f"q{i}", f"a{i}"))
                   for i in range(6)]
        [t.start() for t in threads]; [t.join() for t in threads]
        msgs = chat_store.get_chat(s)["messages"]
        self.assertEqual(len(msgs), 12)
        for i in range(0, 12, 2):                       # every question is followed by its own answer
            self.assertEqual(msgs[i]["content"][1:], msgs[i + 1]["content"][1:])

    def test_list_is_per_project_newest_first_with_counts(self):
        a, b, c = self.sid(), self.sid(), self.sid()
        chat_store.save_turn(self.pid, a, "first chat", "x")
        chat_store.save_turn(self.pid, b, "second chat", "x")
        chat_store.save_turn(self.other, c, "other project", "x")
        chat_store.save_turn(self.pid, a, "first chat again", "y")      # a becomes the newest
        listed = chat_store.list_chats(self.pid)
        self.assertEqual([x["session_id"] for x in listed], [a, b])
        self.assertEqual(listed[0]["questions"], 2)

    def test_long_title_is_shortened(self):
        t = chat_store.make_title("word " * 40)
        self.assertLessEqual(len(t), chat_store.TITLE_MAX); self.assertTrue(t.endswith("…"))
        self.assertEqual(chat_store.make_title("  "), "Untitled chat")

    def test_recent_history_is_the_last_messages_in_order(self):
        s = self.sid()
        for i in range(4):
            chat_store.save_turn(self.pid, s, f"q{i}", f"a{i}")
        self.assertEqual([m["content"] for m in chat_store.recent_history(s, 4)], ["q2", "a2", "q3", "a3"])

    def test_delete(self):
        s = self.sid()
        chat_store.save_turn(self.pid, s, "q", "a")
        self.assertTrue(chat_store.delete_chat(s))
        self.assertIsNone(chat_store.get_chat(s))
        self.assertEqual(chat_store.recent_history(s, 10), [])
        self.assertFalse(chat_store.delete_chat(s))


class ApiTests(_Case):
    def setUp(self):
        super().setUp()
        self.client = TestClient(app)

    def test_endpoints(self):
        s = self.sid()
        chat_store.save_turn(self.pid, s, "hello?", "hi [1]", {"confidence": 0.5})
        listed = self.client.get("/chats", params={"project_id": self.pid}).json()
        self.assertEqual(listed[0]["title"], "hello?")
        self.assertEqual(self.client.get(f"/chats/{s}").json()["messages"][1]["meta"]["confidence"], 0.5)
        with mock.patch("app.api.routes.chats.session_manager.clear") as clear:
            self.assertEqual(self.client.delete(f"/chats/{s}").status_code, 200)
        clear.assert_called_once_with(s)
        self.assertEqual(self.client.get(f"/chats/{s}").status_code, 404)
        self.assertEqual(self.client.delete(f"/chats/{s}").status_code, 404)


class SearchTests(_Case):
    """The search box over "Past chats"."""

    def setUp(self):
        super().setUp()
        self.a, self.b, self.c = self.sid(), self.sid(), self.sid()
        chat_store.save_turn(self.pid, self.a, "What is LPCMCI?", "A causal discovery method for time series [1].")
        chat_store.save_turn(self.pid, self.b, "Explain slide 10", "It shows the rainfall chart for 2019 [1].")
        chat_store.save_turn(self.pid, self.b, "And the autocorrelation?", "Highlighted in red [2].")
        chat_store.save_turn(self.other, self.c, "What is LPCMCI?", "Another project.")

    def ids(self, query):
        return [c["session_id"] for c in chat_store.search_chats(self.pid, query)]

    def test_finds_words_in_titles_questions_and_answers(self):
        self.assertEqual(self.ids("lpcmci"), [self.a])                  # title, any case
        self.assertEqual(self.ids("rainfall"), [self.b])                # in an answer
        self.assertEqual(self.ids("autocorrelation"), [self.b])         # a later question

    def test_every_word_must_be_in_the_chat(self):
        self.assertEqual(self.ids("slide rainfall red"), [self.b])      # spread over messages
        self.assertEqual(self.ids("lpcmci rainfall"), [])

    def test_only_this_project(self):
        self.assertNotIn(self.c, self.ids("LPCMCI"))

    def test_the_matching_part_is_shown(self):
        hit = chat_store.search_chats(self.pid, "rainfall")[0]
        self.assertIn("rainfall chart", hit["match"])
        self.assertEqual(hit["questions"], 2)

    def test_wildcards_are_plain_characters(self):
        self.assertEqual(self.ids("%"), [])
        self.assertEqual(self.ids("_"), [])

    def test_empty_query_finds_nothing(self):
        self.assertEqual(self.ids("   "), [])

    def test_api_with_q(self):
        client = TestClient(app)
        hits = client.get("/chats", params={"project_id": self.pid, "q": "rainfall"}).json()
        self.assertEqual([h["session_id"] for h in hits], [self.b])
        everything = client.get("/chats", params={"project_id": self.pid}).json()
        self.assertEqual(len(everything), 2)

    def test_snippet_cuts_around_the_word(self):
        text = "word " * 60 + "NEEDLE in the middle " + "word " * 60
        piece = chat_store.snippet(text, ["needle"])
        self.assertIn("NEEDLE", piece)
        self.assertTrue(piece.startswith("…") and piece.endswith("…"))
        self.assertLessEqual(len(piece), chat_store.SNIPPET_CHARS + 2)


class QueryRouteTests(_Case):
    def test_reopened_chat_uses_saved_history_when_redis_expired(self):
        s = self.sid()
        chat_store.save_turn(self.pid, s, "What is XGBoost?", "A tree model.")
        seen = {}

        def fake_invoke(state):
            seen["history"] = state["conversation_history"]
            return {**state, "final_answer": "ok", "citations": [], "confidence": 0.5,
                    "follow_up_questions": []}

        with mock.patch.object(q.session_manager, "get_history", return_value=[]), \
             mock.patch.object(q.session_manager, "add_turn"), \
             mock.patch.object(q, "_save_audit"), \
             mock.patch.object(q.qa_chain, "invoke", side_effect=fake_invoke):
            q.query(q.QueryRequest(question="explain it simply", project_id=self.pid, session_id=s, stream=False))
        self.assertEqual([m["content"] for m in seen["history"]], ["What is XGBoost?", "A tree model."])
        # and the new turn was saved to the same chat
        self.assertEqual(len(chat_store.get_chat(s)["messages"]), 4)

    def test_redis_history_wins_when_it_is_longer(self):
        s = self.sid()
        redis = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        with mock.patch.object(q.session_manager, "get_history", return_value=redis), \
             mock.patch.object(q.session_manager, "add_turn"), \
             mock.patch.object(q, "_save_audit"), \
             mock.patch.object(q.qa_chain, "invoke",
                               side_effect=lambda st: {**st, "final_answer": "ok", "citations": [],
                                                       "confidence": 0.1, "follow_up_questions": []}) as inv:
            q.query(q.QueryRequest(question="q", project_id=self.pid, session_id=s, stream=False))
        self.assertEqual(inv.call_args.args[0]["conversation_history"], redis)

    def test_failed_answer_is_not_saved(self):
        s = self.sid()
        with mock.patch.object(q.session_manager, "get_history", return_value=[]), \
             mock.patch.object(q.qa_chain, "invoke", side_effect=RuntimeError("boom")):
            q.query(q.QueryRequest(question="q", project_id=self.pid, session_id=s, stream=False))
        self.assertIsNone(chat_store.get_chat(s))

    def test_save_failure_never_breaks_the_answer(self):
        with mock.patch.object(chat_store, "save_turn", side_effect=RuntimeError("db down")):
            q._save_chat(q.QueryRequest(question="q", project_id=self.pid, session_id="x"), {"final_answer": "a"})


if __name__ == "__main__":
    unittest.main(argv=["x"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
