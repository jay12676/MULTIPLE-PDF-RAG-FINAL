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


if __name__ == "__main__":
    unittest.main()
