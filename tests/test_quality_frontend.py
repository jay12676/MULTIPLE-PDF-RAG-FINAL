"""Host tests (no backend needed): page-view captions, table/figure badges, the quality report table."""
import os, sys, unittest
from unittest import mock

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "frontend"))

from formatting import eval_rows, page_view_caption, pct, source_kind_badge, split_page_tag  # noqa: E402
import api_client  # noqa: E402


class PageViewTests(unittest.TestCase):
    def test_split_page_tag(self):
        self.assertEqual(split_page_tag("The limit is 4,000 IU. [p. 5]"), ("The limit is 4,000 IU.", 5))
        self.assertEqual(split_page_tag("No tag here"), ("No tag here", None))
        self.assertEqual(split_page_tag(None), ("", None))

    def test_captions(self):
        self.assertIn("highlighted in yellow", page_view_caption({"mode": "text", "page": 4, "coverage": 1.0}, 4))
        moved = page_view_caption({"mode": "text", "page": 5, "coverage": 0.9}, 4)
        self.assertIn("Page 5", moved); self.assertIn("continues from page 4", moved)
        self.assertIn("Only part", page_view_caption({"mode": "text", "page": 4, "coverage": 0.3}, 4))
        self.assertIn("table is outlined", page_view_caption({"mode": "region", "page": 2}, 2, "table"))
        self.assertIn("figure is outlined", page_view_caption({"mode": "region", "page": 2}, 2, "figure"))
        self.assertIn("scanned", page_view_caption({"mode": "none", "page": 3, "note": "This page is a scanned image"}, 3))

    def test_badges(self):
        self.assertEqual(source_kind_badge("table"), "📊 Table")
        self.assertEqual(source_kind_badge("figure"), "🖼 Figure")
        self.assertEqual(source_kind_badge("main"), "")
        self.assertEqual(source_kind_badge(None), "")

    def test_page_image_request(self):
        resp = mock.Mock(ok=True, content=b"\x89PNG", headers={"X-Page": "5", "X-Highlight": "text",
                                                                 "X-Coverage": "0.85", "X-Note": ""})
        with mock.patch.object(api_client.requests, "get", return_value=resp) as get:
            out = api_client.APIClient("http://b").get_page_image(chunk_id="c1", quote="q" * 5000)
        self.assertEqual((out["page"], out["mode"], out["coverage"], out["png"]), (5, "text", 0.85, b"\x89PNG"))
        url, kwargs = get.call_args[0][0], get.call_args[1]
        self.assertEqual(url, "http://b/chunks/c1/page-image")
        self.assertEqual(len(kwargs["params"]["quote"]), 2000)                     # long quotes are cut
        with mock.patch.object(api_client.requests, "get", return_value=resp) as get:
            api_client.APIClient("http://b").get_page_image(doc_id="d1", page=3, quote="x")
        self.assertEqual(get.call_args[0][0], "http://b/documents/d1/page-image")
        self.assertEqual(get.call_args[1]["params"]["page"], 3)

    def test_page_image_error(self):
        resp = mock.Mock(ok=False, status_code=404, json=lambda: {"detail": "The PDF file is no longer on disk"})
        with mock.patch.object(api_client.requests, "get", return_value=resp):
            out = api_client.APIClient("http://b").get_page_image(chunk_id="c1")
        self.assertEqual(out, {"error": "The PDF file is no longer on disk"})


class QualityReportTests(unittest.TestCase):
    REPORT = {"results": [
        {"question": "Q1", "type": "fact", "doc": "paper.pdf", "pages": [5], "rank": 2, "facts_found": 1.0},
        {"question": "Q2", "type": "fact", "doc": "paper.pdf", "pages": [9], "rank": None, "right_doc": True, "facts_found": 0.5},
        {"question": "Q3", "type": "fact", "doc": "paper.pdf", "pages": [1], "rank": None, "right_doc": False, "facts_found": 0.0},
        {"question": "Q4", "type": "not_in_docs", "pages": []},
    ]}

    def test_search_only_rows(self):
        rows = eval_rows(self.REPORT)
        self.assertEqual([r["Search"] for r in rows], ["✅ #2", "⚠️ right PDF, other page", "❌ missed", "—"])
        self.assertEqual(rows[0]["Expected source"], "paper.pdf p. 5")
        self.assertEqual(rows[3]["Expected source"], "not in the PDFs")
        self.assertNotIn("Answer", rows[0])

    def test_rows_with_answers(self):
        rep = {"results": [
            {"question": "Q1", "type": "fact", "doc": "a.pdf", "pages": [1], "rank": 1, "answer": "x",
             "correct": 0.5, "cited_right": True},
            {"question": "Q2", "type": "not_in_docs", "pages": [], "answer": "y", "refused_right": False},
        ]}
        rows = eval_rows(rep)
        self.assertEqual(rows[0]["Answer"], "50% of facts · cited ✅")
        self.assertEqual(rows[1]["Answer"], "❌ answered anyway")

    def test_answer_that_could_not_run(self):
        rows = eval_rows({"results": [{"question": "Q", "type": "fact", "doc": "a.pdf", "pages": [1], "rank": 1,
                                        "answer_error": "AI daily limit reached"}]})
        self.assertEqual(rows[0]["Answer"], "⏸ could not run (AI daily limit reached)")

    def test_errors_and_empty(self):
        self.assertEqual(eval_rows({}), [])
        self.assertEqual(eval_rows({"results": [{"question": "Q", "type": "fact", "error": "boom"}]})[0]["Search"], "⚠️ error")
        self.assertEqual((pct(None), pct(0.856)), ("—", "86%"))

    def test_run_request(self):
        resp = mock.Mock(ok=True, json=lambda: {"job_id": "j1"})
        with mock.patch.object(api_client.requests, "post", return_value=resp) as post:
            out = api_client.APIClient("http://b").run_eval("p1", answers=True)
        self.assertEqual(out, {"job_id": "j1"})
        self.assertEqual(post.call_args[1]["params"], {"project_id": "p1", "answers": "true"})


if __name__ == "__main__":
    unittest.main(verbosity=1)
