"""
Tests for section headings in search (app/ingestion/chunker.py, add_section_headings).

A chunk that continues a section on the next page ("- special_character_ratio - encoding_ratio")
never says what it is about; search reads it with its heading ("SQL Injection Feature
Engineering"). The stored text, citations and answers are unchanged.

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_section_headings.py
"""
import os
import shutil
import tempfile
import unittest
import uuid
from unittest import mock

import fitz

from app.ingestion.chunker import Chunker, heading_of, search_text, MAX_HEADING_PAGES
from app.ingestion.pdf_parser import ParsedPage


def _page(n, text):
    return ParsedPage(page_number=n, text=text, has_tables=False, is_ocr=False, word_count=len(text.split()))


FILLER = ("The model is trained on labelled requests collected over several weeks and is "
          "evaluated on a held out period so that its alerts can be trusted by analysts.")
FEATURES = "\n".join(f"-  {f}" for f in (
    "special_character_ratio", "encoding_ratio", "quote-related features", "request_size",
    "response_size", "response_time", "4xx_rate", "5xx_rate", "failed_request_rate",
    "repeated_parameter_attempts", "endpoint_switching_rate", "parameter_switching_rate",
    "parameter_entropy", "unique_endpoints", "unique_parameters", "requests_per_source",
    "payload_length", "keyword_count", "comment_sequence_count", "union_select_count"))


class HeadingRuleTests(unittest.TestCase):
    def test_real_headings(self):
        for line, title in [("15. SQL Injection Feature Engineering", "SQL Injection Feature Engineering"),
                            ("3.2.1 Interventions as Variables", "Interventions as Variables"),
                            ("2. What is DDoS?", "What is DDoS?"),
                            ("7. First Requirement: Understand What", "First Requirement: Understand What"),
                            ("2.3 Model Preference (Occam’s Razor)", "Model Preference (Occam’s Razor)"),
                            ("Chapter 4 Causal Effects", "Causal Effects"),
                            ("Introduction", "Introduction"),
                            ("METHODS:", "Methods")]:
            self.assertEqual(heading_of(line), title, line)

    def test_not_headings(self):
        for line in ["1. Collect the logs from every agent first.",       # a list item (sentence)
                     "2. Otherwise, if",                                    # part of an algorithm
                     "2. Z d-separates X from Y in the subgraph",           # a formula
                     "3. Otherwise, let B \x02 BlockingSet (X, Y)",         # unmapped symbols
                     "1. Counterfactual criterion:",                        # a label
                     "12 Here",  "9 Recall that", "8 Hint: Factorize",      # footnotes
                     "1 The symbols",
                     "8 June 2026 to 7 December 2026",                      # a date
                     "32 Avenue of the Americas, New York, NY 10013-2473, USA",   # an address
                     "The SQLi model can use features describing requests.",
                     "42", ""]:
            self.assertIsNone(heading_of(line), line)


class SearchTextTests(unittest.TestCase):
    def test_heading_is_put_first(self):
        self.assertEqual(search_text("-  encoding_ratio", "SQL Injection Feature Engineering"),
                         "SQL Injection Feature Engineering\n-  encoding_ratio")

    def test_nothing_added_when_it_says_nothing_or_is_there_already(self):
        for section in ["main", "full_document", "table", "figure", "References", "Bibliography",
                        "Introduction", "Conclusions", "results", None, ""]:
            self.assertEqual(search_text("some text", section), "some text", section)
        text = "15. SQL Injection Feature Engineering The SQLi model can use ..."
        self.assertEqual(search_text(text, "SQL Injection Feature Engineering"), text)


class ChunkingTests(unittest.TestCase):
    def test_heading_carries_over_to_the_next_page(self):
        pages = [_page(1, f"14. Time Granularity\n{FILLER}\n15. SQL Injection Feature Engineering\n{FILLER}"),
                 _page(2, FEATURES)]
        chunks = [c for c in Chunker().chunk_document("d", pages) if c.level == 3]
        page2 = [c for c in chunks if c.page_number == 2][0]
        self.assertEqual(page2.section, "SQL Injection Feature Engineering")
        self.assertNotIn("SQL", page2.text)                               # the text itself is unchanged
        self.assertTrue(search_text(page2.text, page2.section).startswith("SQL Injection Feature"))
        self.assertEqual([c for c in chunks if c.page_number == 1][0].section, "Time Granularity")

    def test_window_takes_the_heading_before_it_starts(self):
        long_text = "\n".join([f"1. Alpha Section"] + [FILLER] * 30 + ["2. Beta Section"] + [FILLER] * 30)
        windows = Chunker(chunk_size=200, overlap=20).page_windows([(1, long_text)])
        self.assertEqual(windows[0][2], "Alpha Section")
        self.assertEqual(windows[-1][2], "Beta Section")

    def test_a_heading_does_not_spread_through_a_book(self):
        pages = [(1, f"3. Controlling Confounding Bias\n{FILLER}")] + [(n, FILLER) for n in range(2, 12)]
        by_page = {p: h for p, _, h in Chunker().page_windows(pages)}
        self.assertEqual(by_page[1 + MAX_HEADING_PAGES], "Controlling Confounding Bias")
        self.assertIsNone(by_page[2 + MAX_HEADING_PAGES])


class UpgradeJobTests(unittest.TestCase):
    """An older document (chunks without headings) upgraded on a real database and real indexes."""

    def setUp(self):
        from app.storage import models
        from app.storage.db import SessionLocal, create_tables
        create_tables()
        self.models, self.SessionLocal = models, SessionLocal
        self.tmp = tempfile.mkdtemp(prefix="headings-")
        self.pdf = os.path.join(self.tmp, "wazuh.pdf")
        doc = fitz.open()
        for text in (f"15. SQL Injection Feature Engineering\n{FILLER}",
                     FEATURES,
                     "Network logs alone are generally insufficient for reliable SQL Injection "
                     "modeling, because they do not show the request parameters. " + FILLER):
            page = doc.new_page()
            page.insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=10)
        doc.save(self.pdf); doc.close()
        self.pid = f"headings-{uuid.uuid4().hex[:8]}"
        self.doc_id = str(uuid.uuid4())
        self._index_the_old_way()

    def tearDown(self):
        from app.storage.bm25_store import bm25_store
        from app.storage.vector_store import vector_store
        db = self.SessionLocal()
        db.query(self.models.Chunk).filter_by(project_id=self.pid).delete()
        db.query(self.models.Document).filter_by(project_id=self.pid).delete()
        db.commit(); db.close()
        vector_store.delete_project(self.pid); bm25_store.delete_project(self.pid)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _index_the_old_way(self):
        """What a document indexed before this feature looks like: no headings, headings=NULL."""
        from app.ingestion.pdf_parser import PDFParser
        from app.storage.index_rebuild import rebuild_project_indexes
        pages = PDFParser().parse(self.pdf)
        db = self.SessionLocal()
        db.add(self.models.Document(doc_id=self.doc_id, project_id=self.pid, filename="wazuh.pdf",
                                    file_path=self.pdf, status="indexed", page_count=len(pages)))
        for c in Chunker().chunk_document(self.doc_id, pages):
            db.add(self.models.Chunk(chunk_id=c.chunk_id, doc_id=self.doc_id, project_id=self.pid,
                                     page_number=c.page_number, level=c.level,
                                     section="main" if c.level == 3 else c.section,
                                     text=c.text, word_count=c.word_count))
        db.commit()
        rebuild_project_indexes(db, self.pid)
        db.close()

    def _chunks(self):
        db = self.SessionLocal()
        rows = {c.page_number: (c.chunk_id, c.section) for c in db.query(self.models.Chunk)
                .filter_by(doc_id=self.doc_id, level=3)}
        doc = db.query(self.models.Document).filter_by(doc_id=self.doc_id).first()
        db.close()
        return rows, doc.headings

    def _rank_of_page(self, page):
        """Rank of the page's paragraph chunk among the paragraph chunks search returns."""
        from app.retrieval.hybrid_search import hybrid_search
        paragraphs = {cid: p for p, (cid, _) in self._chunks()[0].items()}
        hits = hybrid_search(self.pid, "What are example features for SQL Injection modeling?", top_k=10)
        pages = [paragraphs[cid] for cid, _ in hits if cid in paragraphs]
        return pages.index(page) + 1

    def _rerank_score_of_page(self, page):
        from app.reasoning.nodes.retriever_node import _retrieve_for_subq
        found = _retrieve_for_subq(self.pid, "What are example features for SQL Injection modeling?")
        return [c.score for c in found if c.page_number == page and c.chunk_id == self._chunks()[0][page][0]][0]

    def test_upgrade_gives_headings_and_search_finds_the_continued_list(self):
        from app.workers.tasks import add_section_headings, upgrade_old_documents
        before, flag = self._chunks()
        self.assertIsNone(flag)
        self.assertEqual(before[2][1], "main")
        rank_before, score_before = self._rank_of_page(2), self._rerank_score_of_page(2)

        with mock.patch.object(add_section_headings, "delay") as queued:
            upgrade_old_documents()
        self.assertIn(mock.call(self.doc_id), queued.call_args_list)      # older document found

        result = add_section_headings.apply(args=[self.doc_id]).get()
        after, flag = self._chunks()
        self.assertEqual(result["status"], "done")
        from app.workers.tasks import HEADINGS_DONE
        self.assertEqual(flag, HEADINGS_DONE)
        self.assertEqual(after[2], (before[2][0], "SQL Injection Feature Engineering"))   # same chunk id
        # Page 1 (the start of the same section) may stay first; the list on page 2 must now
        # beat page 3, which only says the words "SQL Injection modeling", and the re-ranker
        # must now call it relevant (measured: last -> 2nd in search, score -9.2 -> +3.7)
        self.assertLess(self._rank_of_page(2), rank_before)
        self.assertLess(self._rank_of_page(2), self._rank_of_page(3))
        self.assertLess(score_before, 0)
        self.assertGreater(self._rerank_score_of_page(2), 0)

        # every chunk is still in both indexes, exactly once
        from app.storage.bm25_store import bm25_store
        from app.storage.vector_store import vector_store
        db = self.SessionLocal()
        ids = {cid for (cid,) in db.query(self.models.Chunk.chunk_id).filter_by(project_id=self.pid)}
        db.close()
        positions, missing = vector_store.retain(self.pid, ids)
        self.assertEqual((set(positions), missing), (ids, []))
        self.assertEqual(bm25_store.retain(self.pid, ids), ids)

        # a second run does nothing
        self.assertEqual(add_section_headings.apply(args=[self.doc_id]).get()["status"], "skipped")

    def test_new_uploads_are_marked_done(self):
        from app.workers import tasks
        src = open(tasks.__file__, encoding="utf-8").read()
        self.assertIn("doc.headings = HEADINGS_DONE", src)


class SectionLabelTests(unittest.TestCase):
    """A known section name ("Bibliography" in a table of contents) must not label every later page."""

    def _pages(self):
        toc = "Contents\nPreface\nIntroduction\nBibliography\nIndex"
        body = ("Causal models describe how variables respond to interventions, and this chapter builds "
                "the probability background needed for the rest of the book. ") * 4
        return [(1, toc)] + [(p, f"Chapter text page {p}. " + body) for p in range(2, 12)]

    def test_label_stops_after_a_few_pages(self):
        from app.ingestion.chunker import MAX_HEADING_PAGES
        chunker = Chunker()
        pages = self._pages()
        sections = chunker._detect_sections(pages)
        self.assertEqual(chunker._section_for_page(1 + MAX_HEADING_PAGES, sections), "bibliography")
        self.assertEqual(chunker._section_for_page(2 + MAX_HEADING_PAGES, sections), "main")
        labels = {c.page_number: c.section for c in chunker.chunk_document("d", [
            mock.Mock(page_number=p, text=t, has_tables=False, is_scanned=False, visuals=[])
            for p, t in pages])
            if c.level == 3}
        self.assertEqual(labels[11], "main")

    def test_old_labels_are_fixed_without_re_embedding(self):
        from app.workers.tasks import plan_heading_upgrade, plan_label_fixes
        chunker = Chunker()
        pages = self._pages()
        stored = [mock.Mock(chunk_id=f"c{p}", level=3, page_number=p, section="bibliography",
                            text=w) for p, w, _ in chunker.page_windows(pages)]
        fixes = plan_label_fixes(chunker, pages, stored)
        self.assertEqual(fixes.get("c11"), "main")              # far from the contents page
        self.assertNotEqual(fixes.get("c3"), "main")            # still within the 4 pages
        self.assertEqual(plan_heading_upgrade(chunker, pages, stored), {})   # nothing re-embedded


class RerankerSeesTheHeadingTests(unittest.TestCase):
    def test_pairs_carry_the_heading(self):
        from app.reasoning.nodes import retriever_node as R
        from app.retrieval.context_assembler import RetrievedChunk
        chunk = mock.Mock(spec=RetrievedChunk, chunk_id="c1", text=FEATURES, page_number=2, level=3,
                          section="SQL Injection Feature Engineering", score=0.0)
        with mock.patch.object(R, "hybrid_search", return_value=[("c1", 1.0)]), \
             mock.patch.object(R, "assemble_context", return_value=[chunk]), \
             mock.patch.object(R.reranker, "rerank", return_value=[("c1", 0.9)]) as rerank:
            R._retrieve_for_subq("p", "SQL injection features?")
        pairs = rerank.call_args.args[1]
        self.assertTrue(pairs[0][1].startswith("SQL Injection Feature Engineering\n"))


class ShortPageUpgradeTests(unittest.TestCase):
    """Older documents get a passage for their short pages (slides), once, nothing else changes."""

    PAGES = ["Climate study\nKick-off meeting",
             FILLER + " " + FILLER,
             "Rainfall chart\n2019 820 mm\n2020 640 mm",
             "Thanks"]

    def setUp(self):
        from app.storage import models
        from app.storage.db import SessionLocal
        self.models, self.SessionLocal = models, SessionLocal
        self.tmp = tempfile.mkdtemp(prefix="shortpages-")
        self.pdf = os.path.join(self.tmp, "deck.pdf")
        doc = fitz.open()
        for text in self.PAGES:
            page = doc.new_page(width=720, height=405)
            page.insert_textbox(fitz.Rect(40, 40, 680, 380), text, fontsize=14)
        doc.save(self.pdf); doc.close()
        self.pid = f"shortpages-{uuid.uuid4().hex[:8]}"
        self.doc_id = str(uuid.uuid4())
        self._index_before_short_pages()

    def tearDown(self):
        from app.storage.bm25_store import bm25_store
        from app.storage.vector_store import vector_store
        db = self.SessionLocal()
        db.query(self.models.Chunk).filter_by(project_id=self.pid).delete()
        db.query(self.models.Document).filter_by(project_id=self.pid).delete()
        db.commit(); db.close()
        vector_store.delete_project(self.pid); bm25_store.delete_project(self.pid)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _index_before_short_pages(self):
        """Indexed with the old rule: a paragraph passage needed more than 20 words."""
        from app.ingestion.pdf_parser import PDFParser
        from app.storage.index_rebuild import rebuild_project_indexes
        db = self.SessionLocal()
        db.add(self.models.Document(doc_id=self.doc_id, project_id=self.pid, filename="deck.pdf",
                                    file_path=self.pdf, status="indexed", headings="labels-2"))
        for c in Chunker().chunk_document(self.doc_id, PDFParser().parse(self.pdf)):
            if c.level == 3 and c.word_count <= 20:
                continue
            db.add(self.models.Chunk(chunk_id=c.chunk_id, doc_id=self.doc_id, project_id=self.pid,
                                     page_number=c.page_number, level=c.level, section=c.section,
                                     text=c.text, word_count=c.word_count))
        db.commit()
        rebuild_project_indexes(db, self.pid)
        db.close()

    def _paragraph_pages(self):
        db = self.SessionLocal()
        pages = sorted(c.page_number for c in db.query(self.models.Chunk).filter_by(doc_id=self.doc_id, level=3))
        db.close()
        return pages

    def test_plan_finds_only_short_pages_without_a_passage(self):
        from app.workers.tasks import plan_short_pages
        texts = [(i + 1, t) for i, t in enumerate(self.PAGES)]
        old = [mock.Mock(level=3, section="main", page_number=2)]
        self.assertEqual([p for p, _, _ in plan_short_pages(Chunker(), texts, old)], [1, 3])  # "Thanks": 1 word

    def test_upgrade_adds_the_short_slides_once(self):
        from app.workers.tasks import HEADINGS_DONE, add_section_headings, upgrade_old_documents
        self.assertEqual(self._paragraph_pages(), [2])
        with mock.patch.object(add_section_headings, "delay") as queued:
            upgrade_old_documents()
        self.assertIn(mock.call(self.doc_id), queued.call_args_list)      # "labels-2" is out of date
        result = add_section_headings.apply(args=[self.doc_id]).get()
        self.assertEqual(result["short_pages"], 2)
        self.assertEqual(self._paragraph_pages(), [1, 2, 3])

        # the new passages are searchable, and every chunk is in both indexes exactly once
        from app.retrieval.hybrid_search import hybrid_search
        from app.storage.bm25_store import bm25_store
        from app.storage.vector_store import vector_store
        db = self.SessionLocal()
        rows = {c.chunk_id: c.page_number for c in db.query(self.models.Chunk).filter_by(project_id=self.pid)}
        flag = db.query(self.models.Document).filter_by(doc_id=self.doc_id).first().headings
        db.close()
        self.assertEqual(flag, HEADINGS_DONE)
        hits = [rows[cid] for cid, _ in hybrid_search(self.pid, "rainfall 2019 mm", top_k=3) if cid in rows]
        self.assertEqual(hits[0], 3)
        positions, missing = vector_store.retain(self.pid, set(rows))
        self.assertEqual((set(positions), missing), (set(rows), []))
        self.assertEqual(bm25_store.retain(self.pid, set(rows)), set(rows))

        # a second run changes nothing
        self.assertEqual(add_section_headings.apply(args=[self.doc_id]).get()["status"], "skipped")
        self.assertEqual(self._paragraph_pages(), [1, 2, 3])


if __name__ == "__main__":
    unittest.main(argv=["x"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
