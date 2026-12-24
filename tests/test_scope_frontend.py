"""Host tests (no backend needed): duplicate notices, scope labels, request bodies."""
import os, sys, unittest
from unittest import mock

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "frontend"))

from formatting import duplicate_notice, scope_caption, scope_labels, unique_document_count  # noqa: E402
import api_client  # noqa: E402


class FormattingTests(unittest.TestCase):
    def test_duplicate_notice(self):
        self.assertEqual(duplicate_notice([]), "")
        one = duplicate_notice([{"filename": "b.pdf", "duplicate_of": "a.pdf"}])
        self.assertIn('"b.pdf" is the same file as "a.pdf"', one)
        two = duplicate_notice([{"filename": "b.pdf", "duplicate_of": "a.pdf"},
                                {"filename": "d.pdf", "duplicate_of": "c.pdf"}])
        self.assertIn("already uploaded", two); self.assertIn("d.pdf", two)

    def test_scope_caption(self):
        self.assertEqual(scope_caption([]), "")
        self.assertEqual(scope_caption(["a.pdf", "b.pdf"]), "📚 Asked about: a.pdf, b.pdf")

    def test_labels_mark_copies_only(self):
        docs = [{"doc_id": "1", "filename": "a.pdf", "content_hash": "h"},
                {"doc_id": "2", "filename": "a (1).pdf", "content_hash": "h"},
                {"doc_id": "3", "filename": "b.pdf", "content_hash": None}]
        labels = scope_labels(docs)
        self.assertEqual(labels["1"], "a.pdf")
        self.assertTrue(labels["2"].endswith(" · copy"))
        self.assertEqual(labels["3"], "b.pdf")

    def test_unique_count_merges_copies(self):
        docs = [{"filename": "a", "content_hash": "h"}, {"filename": "b", "content_hash": "h"},
                {"filename": "c"}, {"filename": "c"}]
        self.assertEqual(unique_document_count(docs), 2)


class ClientTests(unittest.TestCase):
    def test_doc_ids_sent_only_when_given(self):
        api = api_client.APIClient()
        with mock.patch.object(api_client.requests, "post") as post:
            api.query_stream("q", "p", "s")
            self.assertNotIn("doc_ids", post.call_args.kwargs["json"])
            api.query_stream("q", "p", "s", doc_ids=["x", "y"])
            self.assertEqual(post.call_args.kwargs["json"]["doc_ids"], ["x", "y"])

    def test_upload_result_always_has_duplicates(self):
        api = api_client.APIClient()
        with mock.patch.object(api_client.requests, "post", side_effect=api_client.requests.RequestException("x")):
            f = mock.Mock(); f.name = "a.pdf"; f.getvalue.return_value = b"1"
            self.assertEqual(api.upload_pdfs([f], "p")["duplicates"], [])




class ConfidenceNoteTests(unittest.TestCase):
    def test_note(self):
        from formatting import confidence_note
        self.assertEqual(confidence_note({}), "")
        self.assertEqual(confidence_note({"claims": 6, "backed": 5}), "5 of 6 statements backed by your PDFs")
        self.assertEqual(confidence_note({"claims": 2, "backed": 2, "docs_chosen": 2, "docs_used": 2}),
                         "2 of 2 statements backed by your PDFs · used both chosen PDFs")
        self.assertIn("used 1 of 3 chosen PDFs",
                      confidence_note({"claims": 1, "backed": 1, "docs_chosen": 3, "docs_used": 1}))



class ChatClientTests(unittest.TestCase):
    def test_chat_label(self):
        from formatting import chat_label
        self.assertEqual(chat_label({"title": "What PDF1 is about?"}), "What PDF1 is about?")
        self.assertTrue(chat_label({"title": "x" * 80}).endswith("…"))
        self.assertEqual(chat_label({}), "Untitled chat")

    def test_history_calls_survive_a_dead_backend(self):
        api = api_client.APIClient()
        err = api_client.requests.RequestException("down")
        with mock.patch.object(api_client.requests, "get", side_effect=err), \
             mock.patch.object(api_client.requests, "delete", side_effect=err):
            self.assertEqual(api.list_chats("p"), [])
            self.assertEqual(api.get_chat("s"), {})
            self.assertFalse(api.delete_chat("s"))



class ProjectHelperTests(unittest.TestCase):
    def test_clean_project_name(self):
        from formatting import clean_project_name
        self.assertEqual(clean_project_name("  my internship  "), "my-internship")
        self.assertEqual(clean_project_name("../../etc"), "etc")
        self.assertEqual(clean_project_name("!!!"), "")
        self.assertEqual(len(clean_project_name("a" * 99)), 40)

    def test_project_label(self):
        from formatting import project_label
        self.assertEqual(project_label("default_project", {"documents": 5, "chats": 3}),
                         "default_project · 5 PDFs · 3 chats")
        self.assertEqual(project_label("p", {"documents": 1, "chats": 0}), "p · 1 PDF")
        self.assertEqual(project_label("new-one", None), "new-one · new, empty")

    def test_list_projects_survives_a_dead_backend(self):
        api = api_client.APIClient()
        with mock.patch.object(api_client.requests, "get", side_effect=api_client.requests.RequestException("x")):
            self.assertEqual(api.list_projects(), [])



class CitationStyleTests(unittest.TestCase):
    def test_full_width_citations_render_like_normal_ones(self):
        from formatting import format_answer, trim_partial
        out = format_answer("Pearl says so 【2】 and 【3†L1-L4】.")
        self.assertEqual(out.count("<sup"), 2)
        self.assertNotIn("【", out)
        self.assertEqual(trim_partial("text 【2†L"), "text ")

    def test_feature_calls_send_the_choice(self):
        api = api_client.APIClient()
        ok = mock.Mock(ok=True, json=lambda: [])
        with mock.patch.object(api_client.requests, "request", return_value=ok) as post:
            api.run_gaps("p", ["a", "b"])
            self.assertEqual(post.call_args.kwargs["params"]["doc_ids"], ["a", "b"])
            api.run_gaps("p")
            self.assertNotIn("doc_ids", post.call_args.kwargs["params"])
        with mock.patch.object(api_client.requests, "get", return_value=ok) as get:
            api.get_contradictions("p", ["a"])
            self.assertEqual(get.call_args.kwargs["params"]["doc_ids"], ["a"])



class ProjectNameRuleTests(unittest.TestCase):
    def test_cleaned_names_always_pass_the_backend_rule(self):
        import re
        from formatting import clean_project_name
        backend_rule = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")      # app/storage/project_names.py
        for raw in ("My Internship!", "../../x", "  --a_b--  ", "ünï code", "x" * 99, "-_-a", "Q3 report (v2)"):
            name = clean_project_name(raw)
            if name:
                self.assertTrue(backend_rule.fullmatch(name), (raw, name))



class NotFoundNoticeTests(unittest.TestCase):
    def test_notice(self):
        from formatting import not_found_notice
        self.assertEqual(not_found_notice({"verdict": "supported"}), "")
        self.assertEqual(not_found_notice(None), "")
        plain = not_found_notice({"verdict": "not_found"})
        self.assertIn("don't seem to answer", plain)
        self.assertNotIn("Use these PDFs", plain)
        scoped = not_found_notice({"verdict": "not_found"}, ["a.pdf", "b.pdf"])
        self.assertIn("a.pdf, b.pdf", scoped)
        self.assertIn("Use these PDFs", scoped)

    def test_figure_number_question_suggests_the_page(self):
        from formatting import not_found_notice
        nf = {"verdict": "not_found"}
        for q in ("What does figure 3 say?", "Explain Fig. 2", "what is in table 4"):
            with self.subTest(q=q):
                self.assertIn("page 5", not_found_notice(nf, None, q))
        self.assertNotIn("page 5", not_found_notice(nf, None, "What is LPCMCI?"))
        self.assertEqual(not_found_notice({"verdict": "supported"}, None, "figure 3"), "")


if __name__ == "__main__":
    unittest.main()
