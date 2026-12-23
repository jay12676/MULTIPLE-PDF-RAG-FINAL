"""Tests for follow-up question rewriting (no network, no real model).

Run inside the backend container (the tests/ folder is not baked into the image):
    docker compose exec -T backend python -W ignore - < tests/test_followup.py
"""
import unittest
from types import SimpleNamespace
from unittest import mock

from app.reasoning.nodes import query_contextualizer as qc
from app.reasoning.nodes import query_decomposer as qd
from app.reasoning.nodes import reasoning_node as rn

HIST = [
    {"role": "user", "content": "What is a collider?"},
    {"role": "assistant", "content": "A collider is a node where two arrows meet head-to-head [1]."},
]


def _reply(text, finish="stop"):
    return SimpleNamespace(content=text, response_metadata={"finish_reason": finish})


class NeedsContextTests(unittest.TestCase):
    def test_no_history_never_needs_a_rewrite(self):
        for q in ("Can you say that more simply?", "Why?", "What about the second one?"):
            self.assertFalse(qc.needs_context(q, []))

    def test_follow_ups_are_detected(self):
        for q in ("Can you say that more simply?", "Why does it block the path?", "What about the second one?",
                  "How is it different from the first?", "Give an example of that", "And the other?",
                  "Explain in more detail", "Why?", "Example?", "Tell me more", "Can you rephrase?",
                  "What did they conclude about those?"):
            self.assertTrue(qc.needs_context(q, HIST), q)

    def test_self_contained_questions_are_left_alone(self):
        for q in ("What is d-separation?",
                  "How does the PC algorithm learn a causal graph from data?",
                  "Compare Pearl's book and the LPCMCI slides on identifiability",
                  "List the assumptions behind LPCMCI"):
            self.assertFalse(qc.needs_context(q, HIST), q)

    def test_blank_question(self):
        self.assertFalse(qc.needs_context("   ", HIST))
        self.assertFalse(qc.needs_context("", HIST))


class FormatHistoryTests(unittest.TestCase):
    def test_labels_and_order(self):
        out = qc.format_history(HIST)
        self.assertEqual(out.splitlines()[0], "User: What is a collider?")
        self.assertTrue(out.splitlines()[1].startswith("Assistant: A collider"))

    def test_only_recent_messages_and_long_answers_are_cut(self):
        long = [{"role": "user", "content": f"q{i}"} for i in range(10)]
        self.assertEqual(len(qc.format_history(long).splitlines()), qc.HISTORY_MESSAGES)
        out = qc.format_history([{"role": "assistant", "content": "word " * 400}])
        self.assertLessEqual(len(out), qc.HISTORY_CHARS + 20)
        self.assertTrue(out.endswith("…"))

    def test_newlines_collapse(self):
        self.assertNotIn("\n\n", qc.format_history([{"role": "assistant", "content": "a\n\n\nb"}]))


class CleanRewriteTests(unittest.TestCase):
    def test_plain_question_passes(self):
        self.assertEqual(qc.clean_rewrite("Explain what a collider is in simpler terms?"),
                         "Explain what a collider is in simpler terms?")

    def test_wrappers_are_stripped(self):
        self.assertEqual(qc.clean_rewrite('"What is a collider?"'), "What is a collider?")
        self.assertEqual(qc.clean_rewrite("Standalone question: What is a collider?"), "What is a collider?")
        self.assertEqual(qc.clean_rewrite("```\nWhat is a collider?\n```"), "What is a collider?")

    def test_only_the_first_line_is_used(self):
        self.assertEqual(qc.clean_rewrite("What is a collider?\nBecause the user asked about it."),
                         "What is a collider?")

    def test_refusals_empty_and_rambling_are_rejected(self):
        self.assertIsNone(qc.clean_rewrite(""))
        self.assertIsNone(qc.clean_rewrite("   "))
        self.assertIsNone(qc.clean_rewrite("I'm sorry, I can't help with that."))
        self.assertIsNone(qc.clean_rewrite("x" * 400))


class ContextualizeTests(unittest.TestCase):
    def _run(self, query, reply=None, exc=None, history=HIST):
        with mock.patch.object(qc, "_llm") as llm:
            if exc:
                llm.invoke.side_effect = exc
            else:
                llm.invoke.return_value = reply
            out = qc.contextualize_query(query, history)
            return out, llm.invoke.call_count

    def test_follow_up_is_rewritten(self):
        out, calls = self._run("Can you say that more simply?", _reply("Explain what a collider is in simpler terms."))
        self.assertEqual(out, "Explain what a collider is in simpler terms.")
        self.assertEqual(calls, 1)

    def test_standalone_question_makes_no_model_call(self):
        out, calls = self._run("What is d-separation?", _reply("SHOULD NOT BE USED"))
        self.assertEqual((out, calls), ("What is d-separation?", 0))

    def test_no_history_makes_no_model_call(self):
        out, calls = self._run("Can you say that more simply?", _reply("x"), history=[])
        self.assertEqual((out, calls), ("Can you say that more simply?", 0))

    def test_cut_off_rewrite_is_discarded(self):
        # the real failure: the model ran out of tokens and returned "What is the LPC"
        out, _ = self._run("What about the second one?", _reply("What is the LPC", finish="length"))
        self.assertEqual(out, "What about the second one?")

    def test_model_error_falls_back_to_the_original(self):
        out, _ = self._run("Can you say that more simply?", exc=RuntimeError("429 rate limit"))
        self.assertEqual(out, "Can you say that more simply?")

    def test_unusable_reply_falls_back_to_the_original(self):
        for bad in ("", "I'm sorry, I can't do that.", "y" * 500):
            out, _ = self._run("Why does it block the path?", _reply(bad))
            self.assertEqual(out, "Why does it block the path?", bad[:20])

    def test_prompt_carries_the_conversation_and_the_question(self):
        with mock.patch.object(qc, "_llm") as llm:
            llm.invoke.return_value = _reply("What is a collider?")
            qc.contextualize_query("Why does it block the path?", HIST)
            prompt = llm.invoke.call_args[0][0]
        self.assertIn("User: What is a collider?", prompt)
        self.assertIn("Latest message: Why does it block the path?", prompt)


class PipelineWiringTests(unittest.TestCase):
    def _state(self, q, history=HIST):
        return {"user_query": q, "project_id": "p", "session_id": "s", "conversation_history": history,
                "standalone_query": q, "sub_questions": [], "retrieved_chunks": [],
                "aggregated_evidence": "EVIDENCE", "iterations": 0, "final_answer": "",
                "citations": [], "confidence": 0.0, "follow_up_questions": []}

    def test_decomposer_searches_with_the_rewritten_question(self):
        with mock.patch.object(qd, "contextualize_query", return_value="Explain what a collider is in simpler terms."):
            out = qd.query_decomposer(self._state("Can you say that more simply?"))
        self.assertEqual(out["sub_questions"], ["Explain what a collider is in simpler terms."])
        self.assertEqual(out["standalone_query"], "Explain what a collider is in simpler terms.")
        self.assertEqual(out["user_query"], "Can you say that more simply?")      # the user's words are kept

    def test_decomposer_without_history_is_unchanged(self):
        out = qd.query_decomposer(self._state("What is d-separation?", history=[]))
        self.assertEqual(out["sub_questions"], ["What is d-separation?"])
        self.assertEqual(out["standalone_query"], "What is d-separation?")

    def test_answer_prompt_says_how_the_question_was_understood(self):
        s = self._state("Can you say that more simply?")
        s["standalone_query"] = "Explain what a collider is in simpler terms."
        msg = rn.build_messages(s)[-1]["content"]
        self.assertIn("Question: Can you say that more simply?", msg)
        self.assertIn("(Understood as: Explain what a collider is in simpler terms.)", msg)

    def test_answer_prompt_is_unchanged_for_normal_questions(self):
        msg = rn.build_messages(self._state("What is d-separation?"))[-1]["content"]
        self.assertNotIn("Understood as", msg)
        self.assertIn("Question: What is d-separation?", msg)

    def test_old_state_without_the_new_field_still_works(self):
        s = self._state("What is d-separation?")
        del s["standalone_query"]
        self.assertNotIn("Understood as", rn.build_messages(s)[-1]["content"])


if __name__ == "__main__":
    unittest.main(argv=["followup"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
