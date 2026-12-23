"""
Tests for "show the cited sentence on the PDF page" (app/retrieval/page_view.py and the
/chunks/{id}/page-image and /documents/{id}/page-image endpoints).

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_page_view.py

Every test builds its own small PDF and cleans up after itself. No AI requests.
"""
import os
import shutil
import tempfile
import unittest
import uuid

import fitz

from app.retrieval.page_view import match_quote, render_page_view

LINE_1 = "Both representations have been controversial for almost a century. On the one hand,"
LINE_2 = "economists have embraced these modeling tools, but they continue to question the con-"
LINE_3 = "tent of the parameters they estimate, as explained in the next section of this chapter."
OTHER = "The quick brown fox jumps over the lazy dog while the band plays on the shore."


def _make_pdf(path, pages):
    doc = fitz.open()
    for lines in pages:
        page = doc.new_page(width=595, height=842)
        y = 72
        for line in lines:
            page.insert_text((50, y), line, fontsize=10)
            y += 16
    doc.save(path)
    doc.close()


def _scanned_pdf(path):
    """A page that is only a picture (no text layer), like a scan."""
    src = fitz.open()
    p = src.new_page(width=300, height=200)
    p.insert_text((20, 50), "A scanned sentence on the page", fontsize=12)
    pix = p.get_pixmap()
    doc = fitz.open()
    page = doc.new_page(width=300, height=200)
    page.insert_image(page.rect, pixmap=pix)
    doc.save(path)
    doc.close()
    src.close()


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pageview-")
        self.pdf = os.path.join(self.tmp, "doc.pdf")
        _make_pdf(self.pdf, [[OTHER, OTHER], [OTHER, LINE_1, LINE_2, LINE_3, OTHER], [OTHER, "Second page tail: the end of the quote is here."]])

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class MatchQuoteTests(_Tmp):
    def _page(self, n):
        self.doc = fitz.open(self.pdf)
        return self.doc[n - 1]

    def tearDown(self):
        if getattr(self, "doc", None):
            self.doc.close()
        super().tearDown()

    def test_exact_quote_is_found_line_by_line(self):
        rects, coverage = match_quote(self._page(2), LINE_1 + " " + LINE_2)
        self.assertGreaterEqual(coverage, 0.95)
        self.assertEqual(len(rects), 2)                       # one highlight rectangle per line

    def test_word_broken_over_two_lines_still_matches(self):
        # the quote says "content"; the page has "con-" at a line end and "tent" on the next
        rects, coverage = match_quote(self._page(2), "they continue to question the content of the parameters they estimate")
        self.assertGreaterEqual(coverage, 0.9)
        self.assertEqual(len(rects), 2)

    def test_small_changes_by_the_model_still_match_most_of_it(self):
        rects, coverage = match_quote(self._page(2), "Both representations have been very controversial for almost a whole century.")
        self.assertGreater(coverage, 0.6)
        self.assertTrue(rects)

    def test_a_single_common_word_is_never_highlighted_alone(self):
        # page 1 contains "the" (several times) but none of the rest of the quote
        rects, coverage = match_quote(self._page(1), "the economists modeling the parameters estimate")
        self.assertEqual((rects, coverage), ([], 0.0))

    def test_text_that_is_not_on_the_page(self):
        self.assertEqual(match_quote(self._page(1), "Completely different words about volcanoes and rivers")[1], 0.0)


class RenderTests(_Tmp):
    def test_highlight_on_the_asked_page(self):
        view = render_page_view(self.pdf, 2, quote=LINE_1)
        self.assertEqual((view.page_number, view.mode), (2, "text"))
        self.assertTrue(view.png.startswith(b"\x89PNG"))

    def test_quote_that_is_on_the_next_page_moves_there(self):
        # the chunk says page 2, but the quote is on page 3 (a passage that runs on)
        view = render_page_view(self.pdf, 2, quote="Second page tail: the end of the quote is here.")
        self.assertEqual((view.page_number, view.mode), (3, "text"))

    def test_region_outline_for_a_table_or_figure(self):
        view = render_page_view(self.pdf, 2, bbox="40,60,400,140")
        self.assertEqual(view.mode, "region")

    def test_no_quote_shows_the_page_plainly(self):
        self.assertEqual(render_page_view(self.pdf, 2).mode, "none")

    def test_quote_not_found_says_so(self):
        view = render_page_view(self.pdf, 2, quote="Completely different words about volcanoes and rivers")
        self.assertEqual(view.mode, "none")
        self.assertIn("could not be located", view.note)

    def test_scanned_page_says_it_cannot_mark(self):
        path = os.path.join(self.tmp, "scan.pdf")
        _scanned_pdf(path)
        view = render_page_view(path, 1, quote="A scanned sentence on the page")
        self.assertEqual(view.mode, "none")
        self.assertIn("scanned", view.note)

    def test_page_out_of_range(self):
        with self.assertRaises(ValueError):
            render_page_view(self.pdf, 9, quote=LINE_1)


class EndpointTests(_Tmp):
    def setUp(self):
        super().setUp()
        from app.storage.db import SessionLocal
        from app.storage import models
        self.SessionLocal, self.models = SessionLocal, models
        self.pid = f"pv-{uuid.uuid4().hex[:8]}"
        self.doc_id, self.chunk_id, self.fig_id = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
        db = SessionLocal()
        db.add(models.Document(doc_id=self.doc_id, project_id=self.pid, filename="doc.pdf",
                               file_path=self.pdf, status="indexed", page_count=3))
        db.add(models.Chunk(chunk_id=self.chunk_id, doc_id=self.doc_id, project_id=self.pid,
                            page_number=2, level=3, section="main", text=" ".join([OTHER, LINE_1, LINE_2]),
                            word_count=40))
        db.add(models.Chunk(chunk_id=self.fig_id, doc_id=self.doc_id, project_id=self.pid,
                            page_number=2, level=3, section="figure", text="[Figure on page 2] a chart",
                            word_count=6, bbox="40,60,400,140"))
        db.commit(); db.close()
        from fastapi.testclient import TestClient
        from app.main import app
        self.client = TestClient(app)

    def tearDown(self):
        db = self.SessionLocal()
        db.query(self.models.Chunk).filter_by(project_id=self.pid).delete()
        db.query(self.models.Document).filter_by(project_id=self.pid).delete()
        db.commit(); db.close()
        super().tearDown()

    def test_citation_page_with_highlight(self):
        r = self.client.get(f"/chunks/{self.chunk_id}/page-image", params={"quote": LINE_1})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["content-type"], "image/png")
        self.assertEqual((r.headers["x-page"], r.headers["x-highlight"]), ("2", "text"))

    def test_figure_citation_outlines_the_region(self):
        r = self.client.get(f"/chunks/{self.fig_id}/page-image", params={"quote": "a chart"})
        self.assertEqual(r.headers["x-highlight"], "region")

    def test_without_quote_the_chunk_itself_is_highlighted(self):
        r = self.client.get(f"/chunks/{self.chunk_id}/page-image")
        self.assertEqual(r.headers["x-highlight"], "text")

    def test_document_page_for_contradiction_cards(self):
        r = self.client.get(f"/documents/{self.doc_id}/page-image", params={"page": 2, "quote": LINE_3})
        self.assertEqual((r.status_code, r.headers["x-highlight"]), (200, "text"))

    def test_unknown_chunk_or_page(self):
        self.assertEqual(self.client.get("/chunks/nope/page-image").status_code, 404)
        self.assertEqual(self.client.get(f"/documents/{self.doc_id}/page-image", params={"page": 99}).status_code, 404)

    def test_missing_file_is_a_clear_404(self):
        os.remove(self.pdf)
        r = self.client.get(f"/chunks/{self.chunk_id}/page-image")
        self.assertEqual(r.status_code, 404)
        self.assertIn("no longer on disk", r.json()["detail"])


if __name__ == "__main__":
    unittest.main(argv=["pageview"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
