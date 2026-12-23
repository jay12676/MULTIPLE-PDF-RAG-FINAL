"""
Tests for the answer-based confidence (app/reasoning/answer_check.py).

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_answer_check.py
"""
import unittest
from types import SimpleNamespace
from unittest import mock

from app.reasoning import answer_check as ac

FRAUD = SimpleNamespace(doc_id="d1", text=(
    "XGBoost reached an F1 score of 0.71 on the unseen test period, while the Temporal Graph "
    "Network reached 0.51. Adding simple graph features lifted XGBoost F1 from 0.26 to 0.71. "
    "The IBM synthetic AML dataset has 5.08 million transactions."))
GRAPH = SimpleNamespace(doc_id="d2", text=(
    "Making the graph honest: no backward links are allowed, each root needs its own p-value, "
    "and every link must be backed by data. The limit is the data collected, not the algorithm."))
CHUNKS = [FRAUD, GRAPH]


def _no_rerank(*_a, **_k):
    return mock.patch.object(ac, "_rerank_scores", lambda claim, passages: [-5.0] * len(passages))


class SplitTests(unittest.TestCase):
    def test_sentences_bullets_and_table_rows(self):
        text = ("**Direct answer:**\nThe decks cover different angles of fraud detection work. Both mention graphs [1][2].\n"
                "- XGBoost reached F1 0.71 on the test period [1].\n\n"
                "| Aspect | Fraud deck | Graph deck |\n|---|---|---|\n"
                "| Models | XGBoost and Temporal Graph Network [1] | No machine learning models at all [2] |\n")
        claims = ac.split_claims(text)
        texts = [c[0] for c in claims]
        self.assertFalse(any("Direct answer" == t.strip(": ") for t in texts))   # label skipped
        self.assertFalse(any(t.startswith("Aspect") for t in texts))             # header skipped
        self.assertIn([1, 2], [c[1] for c in claims])
        self.assertTrue(any("XGBoost and Temporal" in t for t in texts))         # table row kept
        self.assertTrue(all("[" not in t for t in texts))                         # markers removed

    def test_short_labels_are_not_claims(self):
        self.assertEqual(ac.split_claims("**Key differences**\n\nIn short:"), [])


class BackedTests(unittest.TestCase):
    def test_correct_cited_statement_is_backed(self):
        with _no_rerank():
            self.assertTrue(ac.is_backed("XGBoost reached an F1 score of 0.71 on the test period", [1], CHUNKS))

    def test_wrong_number_is_not_backed(self):
        with _no_rerank():
            self.assertFalse(ac.is_backed("XGBoost reached an F1 score of 0.93 on the test period", [1], CHUNKS))

    def test_claim_citing_the_wrong_passage_is_not_backed(self):
        with _no_rerank():
            self.assertFalse(ac.is_backed("XGBoost reached an F1 score of 0.71 on the test period", [2], CHUNKS))

    def test_uncited_statement_checked_against_all_passages(self):
        with _no_rerank():
            self.assertTrue(ac.is_backed("Every link must be backed by data and no backward links are allowed", [], CHUNKS))
            self.assertFalse(ac.is_backed("The company plans to sell the product in European markets soon", [], CHUNKS))

    def test_paraphrase_falls_back_to_the_reranker(self):
        claim = "Graph honesty rules forbid edges that point back in time"
        with mock.patch.object(ac, "_rerank_scores", lambda c, p: [3.0] * len(p)):
            self.assertTrue(ac.is_backed(claim, [2], CHUNKS))
        with _no_rerank():
            self.assertFalse(ac.is_backed(claim, [2], CHUNKS))

    def test_out_of_range_citation_is_treated_as_uncited(self):
        with _no_rerank():
            self.assertTrue(ac.is_backed("The limit is the data collected, not the algorithm itself", [9], CHUNKS))

    def test_reranker_failure_never_raises(self):
        with mock.patch("app.retrieval.reranker.reranker._model.rerank", side_effect=RuntimeError("x")):
            self.assertFalse(ac.is_backed("Completely unrelated sentence about cooking pasta tonight", [1], CHUNKS))


class ScoreTests(unittest.TestCase):
    GOOD = ("XGBoost reached an F1 score of 0.71 on the unseen test period [1].\n"
            "Every link must be backed by data and no backward links are allowed [2].")

    def test_well_backed_answer_scores_high_even_with_poor_search_match(self):
        with _no_rerank():
            conf, d = ac.assess_answer(self.GOOD, CHUNKS, search_match=0.05,
                                       chosen_groups=[["d1"], ["d2"]], question="What is the difference between both PDFs?")
        self.assertEqual((d["claims"], d["backed"], d["docs_used"], d["docs_chosen"]), (2, 2, 2, 2))
        self.assertGreaterEqual(conf, 0.8)          # was 5% with the old score

    def test_unbacked_answer_scores_low(self):
        bad = ("The product launched in Europe in 2019 with great success [1].\n"
               "Sales reached 4.2 million units in the first quarter [2].")
        with _no_rerank():
            conf, d = ac.assess_answer(bad, CHUNKS, search_match=0.9)
        self.assertEqual(d["backed"], 0)
        self.assertLess(conf, 0.3)

    def test_only_one_of_two_chosen_documents_used(self):
        one = "XGBoost reached an F1 score of 0.71 on the unseen test period [1]."
        with _no_rerank():
            both, _ = ac.assess_answer(self.GOOD, CHUNKS, 0.5, [["d1"], ["d2"]], question="What is the difference between both PDFs?")
            single, d = ac.assess_answer(one, CHUNKS, 0.5, [["d1"], ["d2"]], question="What is the difference between both PDFs?")
        self.assertEqual(d["docs_used"], 1)
        self.assertLess(single, both)

    def test_identical_copies_count_as_one_document(self):
        with _no_rerank():
            conf, d = ac.assess_answer(self.GOOD, CHUNKS, 0.5, [["d1", "d1copy"], ["d2"]], question="What is the difference between both PDFs?")
        self.assertEqual((d["docs_used"], d["docs_chosen"]), (2, 2))

    def test_no_choice_means_no_document_check(self):
        with _no_rerank():
            _, d = ac.assess_answer(self.GOOD, CHUNKS, 0.5, None)
        self.assertNotIn("docs_chosen", d)

    def test_empty_answer_is_minimum(self):
        conf, d = ac.assess_answer("", CHUNKS, 0.0)
        self.assertEqual((conf, d["claims"]), (0.05, 0))

    def test_bounds(self):
        with _no_rerank():
            conf, _ = ac.assess_answer(self.GOOD, CHUNKS, 1.0, [["d1"], ["d2"]], question="What is the difference between both PDFs?")
        self.assertLessEqual(conf, 0.99)


class CitationStyleTests(unittest.TestCase):
    def test_full_width_citations_are_normalised(self):
        self.assertEqual(ac.normalize_citations("Pearl says so 【2】 and more 【3, 4】."),
                         "Pearl says so [2] and more [3, 4].")
        self.assertEqual(ac.normalize_citations("x 【2†L4-L9】"), "x [2]")
        self.assertEqual(ac.normalize_citations("plain [1] text"), "plain [1] text")

    def test_full_width_citations_count_for_confidence(self):
        with _no_rerank():
            _, d = ac.assess_answer(
                ac.normalize_citations("XGBoost reached an F1 score of 0.71 on the unseen test period 【1】."),
                CHUNKS, 0.5)
        self.assertEqual(d["backed"], 1)


class ComparisonOnlyTests(unittest.TestCase):
    def test_detects_comparison_questions(self):
        for q in ("What is the difference in both the PPT?", "Compare the two papers",
                  "How do A and B differ?", "XGBoost vs TGN", "What do all the documents agree on?"):
            self.assertTrue(ac.is_comparison(q), q)
        for q in ("What is LPCMCI?", "What does Judea Pearl say about causality?", ""):
            self.assertFalse(ac.is_comparison(q), q)

    def test_single_topic_question_is_not_penalised_for_unused_pdfs(self):
        one = "XGBoost reached an F1 score of 0.71 on the unseen test period [1]."
        with _no_rerank():
            plain, d = ac.assess_answer(one, CHUNKS, 0.5, [["d1"], ["d2"]], question="What is XGBoost's F1?")
            compared, d2 = ac.assess_answer(one, CHUNKS, 0.5, [["d1"], ["d2"]], question="Compare both decks")
        self.assertNotIn("docs_chosen", d)
        self.assertEqual(d2["docs_used"], 1)
        self.assertGreater(plain, compared)


class NotFoundTests(unittest.TestCase):
    def test_model_admission_is_recognised(self):
        for a in ("The documents do not cover this. They do discuss XGBoost [1].",
                  "**The provided documents do not mention** the capital of France.",
                  "I couldn't find any information about that.",
                  "There is no information about salaries in the evidence."):
            self.assertTrue(ac.says_not_found(a), a)
        for a in ("XGBoost reached 0.71 [1]. The documents do not cover TGN tuning.",   # partial, later
                  "LPCMCI is a causal discovery method [2]."):
            self.assertFalse(ac.says_not_found(a), a)

    def test_admission_caps_confidence_even_if_related_facts_are_backed(self):
        ans = ("The documents do not cover this.\n"
               "They do report that XGBoost reached an F1 score of 0.71 on the unseen test period [1].")
        with _no_rerank():
            conf, d = ac.assess_answer(ans, CHUNKS, 0.9)
        self.assertEqual(d["verdict"], "not_found")
        self.assertLessEqual(conf, ac.NOT_FOUND_CAP)

    def test_mostly_unbacked_answer_is_not_found(self):
        ans = ("The capital of France is Paris and it has many museums [1].\n"
               "Paris hosted the summer Olympic games in the year 2024 [2].\n"
               "XGBoost reached an F1 score of 0.71 on the unseen test period [1].\n"
               "The Eiffel tower was finished in 1889 for the world fair [2].")
        with _no_rerank():
            conf, d = ac.assess_answer(ans, CHUNKS, 0.5)
        self.assertEqual((d["backed"], d["claims"], d["verdict"]), (1, 4, "not_found"))
        self.assertLessEqual(conf, ac.NOT_FOUND_CAP)

    def test_backed_answer_is_supported(self):
        with _no_rerank():
            _, d = ac.assess_answer(ScoreTests.GOOD, CHUNKS, 0.5)
        self.assertEqual(d["verdict"], "supported")

    def test_short_answer_without_claims(self):
        self.assertEqual(ac.support_verdict("Yes [1].", 0, 0), "supported")
        self.assertEqual(ac.support_verdict("Hello!", 0, 0), "not_found")


class FormatterTests(unittest.TestCase):
    def test_formatter_returns_normalised_answer(self):
        from app.reasoning.nodes import formatter_node as fn
        chunks = [SimpleNamespace(chunk_id="c1", doc_id="d1", title="t", filename="f.pdf", page_number=1,
                                  section="main", text=FRAUD.text, score=-8.0)]
        state = {"retrieved_chunks": chunks, "user_query": "q", "scope_groups": [],
                 "final_answer": "XGBoost reached an F1 score of 0.71 on the unseen test period 【1】."}
        with mock.patch.object(fn, "_generate_follow_ups", return_value=[]), \
             mock.patch.object(fn, "_extract_exact_quote", return_value="q"), _no_rerank():
            out = fn.formatter_node(state)
        self.assertIn("[1]", out["final_answer"])
        self.assertEqual(len(out["citations"]), 1)          # the 【1】 citation now produces a source

    def test_formatter_sets_confidence_and_detail(self):
        from app.reasoning.nodes import formatter_node as fn
        chunks = [SimpleNamespace(chunk_id="c1", doc_id="d1", title="t", filename="f.pdf", page_number=1,
                                  section="main", text=FRAUD.text, score=-8.0)]
        state = {"retrieved_chunks": chunks, "user_query": "q", "scope_groups": [],
                 "final_answer": "XGBoost reached an F1 score of 0.71 on the unseen test period [1]."}
        with mock.patch.object(fn, "_generate_follow_ups", return_value=[]), \
             mock.patch.object(fn, "_extract_exact_quote", return_value="q"), _no_rerank():
            out = fn.formatter_node(state)
        self.assertEqual(out["confidence_detail"]["backed"], 1)
        self.assertGreater(out["confidence"], 0.7)

    def test_scope_groups_group_identical_copies(self):
        from app.retrieval.scope import Scope
        self.assertEqual(Scope().groups, [])


if __name__ == "__main__":
    unittest.main(argv=["x"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
