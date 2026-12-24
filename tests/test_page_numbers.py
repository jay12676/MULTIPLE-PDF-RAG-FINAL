"""
Tests for printed page and slide numbers (app/ingestion/page_numbers.py) and for questions that
name them ("slide 10", "page 20"). The PDFs are generated here; no AI is called.

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_page_numbers.py
"""
import os
import shutil
import tempfile
import unittest
import uuid
from unittest import mock

import fitz

from app.ingestion import page_numbers as PN


def _deck(path, numbers):
    """A slide deck: `numbers[i]` is printed at the bottom of page i+1 (None = no number)."""
    doc = fitz.open()
    for i, n in enumerate(numbers):
        page = doc.new_page(width=720, height=405)
        page.insert_text((60, 80), f"Slide title {i + 1}", fontsize=24)
        page.insert_text((60, 140), "A short point about the method and its results.", fontsize=14)
        if n is not None:
            page.insert_text((680, 395), str(n), fontsize=9)
    doc.save(path); doc.close()


def _book(path, pages=30, front=4):
    """A book whose page labels start counting after `front` pages of front matter."""
    doc = fitz.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 100), f"Chapter text on sheet {i + 1}.", fontsize=12)
    doc.set_page_labels([{"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1},
                         {"startpage": front, "prefix": "", "style": "D", "firstpagenum": 1}])
    doc.save(path); doc.close()


class FindTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pagenum-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _path(self, name):
        return os.path.join(self.tmp, name)

    def test_slide_numbers_in_the_margin(self):
        # title and section slides unnumbered; slide 3 is shown on two pages (an animation)
        p = self._path("deck.pdf")
        _deck(p, [None, 1, 2, None, 3, 3, 4, 5])
        found = PN.printed_numbers(p)
        self.assertEqual(found, {2: 1, 3: 2, 5: 3, 6: 3, 7: 4, 8: 5})
        stored = PN.to_json(found)
        self.assertEqual(PN.pdf_pages_for(stored, 3), [5, 6])
        self.assertEqual(PN.printed_of(stored, 7), 4)
        self.assertIsNone(PN.printed_of(stored, 1))

    def test_book_page_labels(self):
        p = self._path("book.pdf")
        _book(p, pages=30, front=4)
        found = PN.printed_numbers(p)
        self.assertEqual(found[5], 1)                     # book page 1 is PDF page 5
        self.assertEqual(found[30], 26)
        self.assertNotIn(2, found)                        # "ii" is not a page number
        self.assertEqual(PN.pdf_pages_for(PN.to_json(found), 20), [24])

    def test_stray_numbers_are_not_page_numbers(self):
        p = self._path("chart.pdf")
        doc = fitz.open()
        for i in range(6):
            page = doc.new_page()
            page.insert_text((300, 400), str(90 - i * 7), fontsize=12)     # chart values mid-page
        doc.save(p); doc.close()
        self.assertEqual(PN.printed_numbers(p), {})

    def test_numbers_that_go_down_are_not_trusted(self):
        p = self._path("odd.pdf")
        _deck(p, [9, 3, 7, 1, 8, 2])
        self.assertEqual(PN.printed_numbers(p), {})

    def test_bad_stored_value_is_harmless(self):
        for bad in (None, "", "not json", "[1, 2]"):
            with self.subTest(bad=bad):
                self.assertEqual(PN.pdf_pages_for(bad, 3), [])
                self.assertIsNone(PN.printed_of(bad, 3))


class TargetTests(unittest.TestCase):
    STORED = PN.to_json({21: 10, 22: 10, 23: 10, 24: 10, 25: 11})

    def test_slide_question_uses_the_printed_number(self):
        from app.reasoning.nodes.retriever_node import target_pages
        self.assertEqual(target_pages([10], self.STORED, slide=True), {21, 22, 23, 24})

    def test_page_question_tries_both(self):
        from app.reasoning.nodes.retriever_node import target_pages
        self.assertEqual(target_pages([10], self.STORED), {10, 21, 22, 23, 24})

    def test_document_without_numbers_uses_the_pdf_page(self):
        from app.reasoning.nodes.retriever_node import target_pages
        self.assertEqual(target_pages([10], "{}", slide=True), {10})
        self.assertEqual(target_pages([10], None), {10})

    def test_slide_word(self):
        from app.reasoning.nodes.retriever_node import asks_for_slide
        self.assertTrue(asks_for_slide("Explain slide 10"))
        self.assertFalse(asks_for_slide("What is on page 10?"))
        self.assertFalse(asks_for_slide("How many slides are there?"))


class DbTests(unittest.TestCase):
    """Real database rows (throwaway project), real PDFs, real re-ranker."""

    def setUp(self):
        from app.storage import models
        from app.storage.db import SessionLocal
        self.models, self.SessionLocal = models, SessionLocal
        self.pid = f"pagenum-{uuid.uuid4().hex[:8]}"
        self.tmp = tempfile.mkdtemp(prefix="pagenum-db-")

    def tearDown(self):
        db = self.SessionLocal()
        db.query(self.models.Chunk).filter_by(project_id=self.pid).delete()
        db.query(self.models.Document).filter_by(project_id=self.pid).delete()
        db.commit(); db.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _doc(self, pages, stored=None, path=None):
        db = self.SessionLocal()
        d = self.models.Document(doc_id=str(uuid.uuid4()), project_id=self.pid, filename="deck.pdf",
                                 status="indexed", page_numbers=stored, file_path=path, page_count=len(pages))
        db.add(d); db.flush()
        for p in pages:
            db.add(self.models.Chunk(chunk_id=str(uuid.uuid4()), doc_id=d.doc_id, project_id=self.pid,
                                     page_number=p, level=3, word_count=30, section="main",
                                     text=f"Content of PDF page {p}: a diagram of the causal graph "
                                          f"with three variables and their links over time."))
        db.commit(); doc_id = d.doc_id; db.close()
        return doc_id

    def test_slide_question_finds_the_slide_that_says_it(self):
        from app.reasoning.nodes import retriever_node as rn
        doc = self._doc(range(1, 26), PN.to_json({21: 10, 22: 10, 25: 11}))
        with mock.patch.object(rn, "_retrieve_for_subq", return_value=[]):
            out = rn.retriever_node({"project_id": self.pid, "sub_questions": ["q"], "doc_ids": [doc],
                                     "standalone_query": "Explain slide 10"})
        # the slide's own pages, then the page after them (the slide's text often continues)
        self.assertEqual(sorted(c.page_number for c in out["retrieved_chunks"]), [21, 22, 23])

    def test_page_only_question_uses_the_page_and_the_next_not_search_noise(self):
        from app.reasoning.nodes import retriever_node as rn
        from app.retrieval.context_assembler import RetrievedChunk
        doc = self._doc([1, 2, 23, 24, 25], PN.to_json({23: 1, 24: 2, 25: 3}))
        noise = RetrievedChunk("noise", doc, "deck.pdf", "deck", 445, "figure", "[Figure on page 445]", 5.0)
        with mock.patch.object(rn, "_retrieve_for_subq", return_value=[noise]):
            out = rn.retriever_node({"project_id": self.pid, "sub_questions": ["q"], "doc_ids": [doc],
                                     "standalone_query": "What is on page 1?"})
        pages = [c.page_number for c in out["retrieved_chunks"]]
        self.assertEqual(pages[:2], [1, 23] if pages[0] == 1 else [23, 1])   # PDF page 1, book page 1
        self.assertIn(24, pages)                                     # the page after book page 1
        self.assertNotIn(445, pages)                                 # no search noise

    def test_question_with_a_topic_keeps_the_normal_search(self):
        from app.reasoning.nodes import retriever_node as rn
        from app.retrieval.context_assembler import RetrievedChunk
        doc = self._doc([3, 9])
        found = RetrievedChunk("found", doc, "deck.pdf", "deck", 9, "main", "the rainfall results", 5.0)
        with mock.patch.object(rn, "_retrieve_for_subq", return_value=[found]):
            out = rn.retriever_node({"project_id": self.pid, "sub_questions": ["q"], "doc_ids": [doc],
                                     "standalone_query": "What rainfall result is on page 3?"})
        self.assertEqual([c.page_number for c in out["retrieved_chunks"]], [3, 9])

    def test_page_only_wording(self):
        from app.reasoning.nodes.retriever_node import is_page_only
        for q in ("What is on page 1?", "Explain slide 10", "What does the chart on page 5 show?",
                  "Summarize pages 3-5", "Describe slide 4 please"):
            with self.subTest(q=q):
                self.assertTrue(is_page_only(q))
        for q in ("What does page 12 say about SQL injection?", "What is the main result on page 3?",
                  "What is LPCMCI?", "What is on the cover?"):
            with self.subTest(q=q):
                self.assertFalse(is_page_only(q))

    def test_the_ai_is_told_what_a_printed_number_is(self):
        from app.reasoning.nodes.reasoning_node import _SYSTEM
        self.assertIn("printed number", _SYSTEM)
        self.assertIn("Slide N", _SYSTEM)

    def test_evidence_shows_the_printed_number(self):
        from app.reasoning.nodes.aggregator_node import aggregator_node, page_label
        from app.retrieval.context_assembler import RetrievedChunk
        doc = self._doc([21, 3], PN.to_json({21: 10}))
        chunks = [RetrievedChunk("a", doc, "deck.pdf", "deck", 21, "main", "text", 1.0),
                  RetrievedChunk("b", doc, "deck.pdf", "deck", 3, "main", "text", 0.5)]
        evidence = aggregator_node({"retrieved_chunks": chunks})["aggregated_evidence"]
        self.assertIn("Page 21 (printed number 10)", evidence)
        self.assertIn("Page 3  |", evidence)                           # no printed number: unchanged
        self.assertEqual(page_label(5, PN.to_json({5: 5})), "Page 5")    # same number: not repeated

    def test_task_stores_the_numbers(self):
        from app.workers.tasks import find_page_numbers
        path = os.path.join(self.tmp, "deck.pdf")
        _deck(path, [None, 1, 2, 3])
        doc = self._doc([1], None, path)
        find_page_numbers(doc)
        db = self.SessionLocal()
        stored = db.query(self.models.Document).filter_by(doc_id=doc).first().page_numbers
        db.close()
        self.assertEqual(PN.pdf_pages_for(stored, 2), [3])

    def test_older_documents_are_upgraded(self):
        from app.workers import tasks
        doc = self._doc([1], None)
        with mock.patch.object(tasks.find_page_numbers, "delay") as numbers, \
             mock.patch.object(tasks.add_section_headings, "delay"):
            tasks.upgrade_old_documents()
        self.assertIn(doc, [c.args[0] for c in numbers.call_args_list])


if __name__ == "__main__":
    unittest.main(argv=["page_numbers"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
