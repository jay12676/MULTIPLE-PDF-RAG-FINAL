"""
Tests for frontend/chat_export.py (the "⬇ Markdown" and "⬇ PDF" buttons of a chat).

Needs nothing but Python and PyMuPDF, run from the project root:

    python -m unittest tests.test_chat_export -v
"""
import unittest
from datetime import datetime

from frontend.chat_export import chat_html, chat_markdown, chat_pdf, export_filename

NOW = datetime(2026, 12, 24, 10, 30)

CHAT = [
    {"role": "user", "content": "What does the chart on page 5 show?"},
    {"role": "assistant",
     "content": "Three time series $x^{1}$, $x^{2}$ around a globe [1].\n\n- First point [2].\n- Second point.",
     "meta": {"confidence": 0.85,
              "citations": [
                  {"number": 1, "filename": "LPCMCI.pdf", "page_number": 5, "section": "figure"},
                  {"number": 2, "filename": "LPCMCI.pdf", "page_number": 6, "section": "main"},
                  {"number": 2, "filename": "LPCMCI.pdf", "page_number": 6, "section": "main"},
              ]},
     "scope": ["LPCMCI.pdf"]},
    {"role": "user", "content": "And the table?"},
    {"role": "assistant", "content": "| A | B |\n|---|---|\n| 1 | 2 |", "meta": {}},
]


class MarkdownTests(unittest.TestCase):

    def setUp(self):
        self.md = chat_markdown(CHAT, "What does the chart on page 5 show?", "default_project", NOW)

    def test_title_project_and_date(self):
        self.assertTrue(self.md.startswith("# DocuMind chat: What does the chart on page 5 show?"))
        self.assertIn("Project: default_project · Downloaded 24 Dec 2026, 10:30", self.md)

    def test_every_question_with_its_answer_in_order(self):
        self.assertIn("## 1. What does the chart on page 5 show?", self.md)
        self.assertIn("## 2. And the table?", self.md)
        self.assertLess(self.md.index("Three time series"), self.md.index("## 2."))
        self.assertIn("| 1 | 2 |", self.md)

    def test_confidence_scope_and_sources(self):
        self.assertIn("**Confidence:** 85%", self.md)
        self.assertIn("**Asked about:** LPCMCI.pdf", self.md)
        self.assertIn("- [1] LPCMCI.pdf, page 5 (chart or figure)", self.md)
        self.assertIn("- [2] LPCMCI.pdf, page 6", self.md)
        self.assertEqual(self.md.count("- [2]"), 1)                 # the same source only once

    def test_answer_without_meta_has_no_empty_sections(self):
        part = self.md[self.md.index("## 2."):]
        self.assertNotIn("Confidence", part)
        self.assertNotIn("Sources", part)

    def test_odd_citation_style_is_normalised(self):
        md = chat_markdown([{"role": "user", "content": "q"},
                            {"role": "assistant", "content": "A claim 【2†L4-L9】."}], now=NOW)
        self.assertIn("A claim [2].", md)

    def test_question_left_without_answer(self):
        md = chat_markdown([{"role": "user", "content": "Unanswered?"}], now=NOW)
        self.assertIn("## 1. Unanswered?", md)
        self.assertIn("No answer was saved", md)

    def test_empty_chat_never_raises(self):
        self.assertIn("DocuMind chat: Untitled", chat_markdown([], now=NOW))
        chat_markdown(None)
        chat_markdown([{"role": "assistant"}, {"role": "user"}, {}])


class PdfTests(unittest.TestCase):

    def test_pdf_has_the_whole_chat(self):
        import fitz
        data = chat_pdf(CHAT, "Chart question", "default_project", NOW)
        self.assertTrue(data.startswith(b"%PDF"))
        doc = fitz.open("pdf", data)
        text = "".join(p.get_text() for p in doc)
        for part in ("DocuMind chat: Chart question", "1. What does the chart on page 5 show?",
                     "2. And the table?", "Confidence: 85%", "LPCMCI.pdf, page 5 (chart or figure)"):
            self.assertIn(part, text.replace("ﬁ", "fi"), part)
        self.assertNotIn("$", text)                                  # formulas rendered, not raw
        self.assertEqual(doc.metadata["title"], "DocuMind chat: Chart question")

    def test_long_chat_spreads_over_pages_and_stays_small(self):
        import fitz
        long_chat = []
        for i in range(30):
            long_chat += [{"role": "user", "content": f"Question {i}?"},
                          {"role": "assistant", "content": "A long answer with a ⫫ b and α ≤ β. " * 20,
                           "meta": {"confidence": 0.5}}]
        data = chat_pdf(long_chat, "Long", "", NOW)
        self.assertGreater(fitz.open("pdf", data).page_count, 3)
        self.assertLess(len(data), 600_000)                           # fonts cut to the letters used

    def test_dark_theme_colours_are_dropped_for_paper(self):
        html = chat_html(CHAT, "t", "", NOW)
        self.assertNotIn("#E2E8F0", html)                            # light text on white paper
        self.assertNotIn("style=", html)

    def test_html_in_a_question_is_escaped(self):
        html = chat_html([{"role": "user", "content": "<script>alert(1)</script>"},
                          {"role": "assistant", "content": "<b onmouseover=x>hi</b>"}], now=NOW)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<b onmouseover", html)


class FileNameTests(unittest.TestCase):

    def test_safe_file_names(self):
        self.assertEqual(export_filename("What is on page 1?", "pdf"), "documind-what-is-on-page-1.pdf")
        self.assertEqual(export_filename("", "md"), "documind-chat.md")
        self.assertEqual(export_filename("../../etc/passwd", "md"), "documind-etc-passwd.md")
        self.assertLessEqual(len(export_filename("x" * 300, "pdf")), 64)


if __name__ == "__main__":
    unittest.main()
