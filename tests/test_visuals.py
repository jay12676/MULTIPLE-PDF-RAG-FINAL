"""
Tests for reading tables and figures (app/ingestion/visuals.py, the chunker's visual chunks
and the read_visuals background job).

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_visuals.py

The image model is replaced by a fake, so these cost no AI requests.
"""
import os
import shutil
import tempfile
import time
import unittest
import uuid
from unittest import mock

import fitz

from app.config import settings
from app.ingestion import visuals as V


def _table_page(doc):
    """A ruled 3x3 table with a caption below it."""
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 80), "Some text above the table.", fontsize=11)
    x0, y0, cw, rh = 60, 100, 150, 24
    rows = [["Region", "Q1", "Q2"], ["North", "120", "140"], ["South", "90", "75"]]
    for r in range(4):
        page.draw_line((x0, y0 + r * rh), (x0 + 3 * cw, y0 + r * rh))
    for c in range(4):
        page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + 3 * rh))
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            page.insert_text((x0 + c * cw + 6, y0 + r * rh + 16), cell, fontsize=10)
    page.insert_text((60, y0 + 3 * rh + 20), "Table 1: Sales by region and quarter.", fontsize=10)
    return page


def _chart_page(doc, with_logo=True):
    """A bar chart drawn with vector shapes, a caption, some text and a tiny logo."""
    page = doc.new_page(width=595, height=842)
    for i, line in enumerate(["Body text of the paper. " * 6] * 8):
        page.insert_text((50, 60 + i * 14), line[:95], fontsize=9)
    base_y = 520
    for i, h in enumerate([80, 140, 200, 110, 170]):
        page.draw_rect(fitz.Rect(120 + i * 60, base_y - h, 160 + i * 60, base_y), color=(0, 0, 0), fill=(0.2, 0.4, 0.8))
    page.draw_line((110, base_y), (440, base_y)); page.draw_line((110, base_y), (110, 300))
    page.insert_text((120, base_y + 30), "Figure 2: Yearly growth of the five regions.", fontsize=10)
    if with_logo:
        page.draw_rect(fitz.Rect(540, 20, 560, 40), color=(1, 0, 0), fill=(1, 0, 0))   # an icon
    return page


def _slide_page(doc):
    """A slide: a picture covering most of the page and little text."""
    src = fitz.open(); sp = src.new_page(width=400, height=300)
    sp.draw_rect(sp.rect, fill=(0.9, 0.9, 0.2)); pix = sp.get_pixmap(); src.close()
    page = doc.new_page(width=960, height=540)
    page.insert_image(fitz.Rect(40, 60, 920, 500), pixmap=pix)
    page.insert_text((40, 40), "RESULTS", fontsize=20)
    return page


class TableTests(unittest.TestCase):
    def test_markdown_with_header_and_parts(self):
        rows = [["A", "B"]] + [[str(i), str(i * 2)] for i in range(5)]
        parts = V.table_to_markdown_parts(rows, rows_per_part=2)
        self.assertEqual(len(parts), 3)
        for part in parts:
            self.assertTrue(part.startswith("| A | B |\n|---|---|"))      # header repeated
        self.assertIn("| 4 | 8 |", parts[-1])

    def test_cells_are_cleaned(self):
        md = V.table_to_markdown_parts([["Name", "Note"], ["x", "a|b\nc"], [None, ""]])[0]
        self.assertIn("| x | a/b c |", md)
        self.assertEqual(md.count("\n"), 2)                                  # the empty row is dropped

    def test_ghost_columns_are_dropped(self):
        md = V.table_to_markdown_parts([["Region", "", "Q1", None], ["North", "", "120", ""]])[0]
        self.assertEqual(md, "| Region | Q1 |\n|---|---|\n| North | 120 |")

    def test_too_small_is_not_a_table(self):
        self.assertEqual(V.table_to_markdown_parts([["only one row"]]), [])
        self.assertEqual(V.table_to_markdown_parts([["a"], ["b"]]), [])

    def test_ruled_table_is_found_with_its_caption(self):
        doc = fitz.open()
        page = _table_page(doc)
        items = V.find_visuals(page, 1)
        tables = [i for i in items if i.kind == "table"]
        self.assertEqual(len(tables), 1)
        self.assertIn("| Region | Q1 | Q2 |", tables[0].text)
        self.assertIn("| North | 120 | 140 |", tables[0].text)
        self.assertTrue(tables[0].caption.startswith("Table 1"))
        self.assertFalse([i for i in items if i.kind == "figure"])           # the table's lines are not a figure
        doc.close()


class FigureFindTests(unittest.TestCase):
    def test_drawn_chart_is_a_figure_and_the_icon_is_not(self):
        doc = fitz.open()
        items = V.find_visuals(_chart_page(doc), 3)
        figs = [i for i in items if i.kind == "figure"]
        self.assertEqual(len(figs), 1)
        self.assertFalse(figs[0].whole_page)
        self.assertTrue(figs[0].caption.startswith("Figure 2"))
        x0, y0, x1, y1 = figs[0].bbox
        self.assertTrue(x0 < 130 and x1 > 400 and y0 < 330 and y1 >= 520)   # covers the bars
        doc.close()

    def test_chart_of_separate_bars_next_to_a_table(self):
        """Each bar alone is too small to be a figure; together they are one chart."""
        doc = fitz.open()
        page = _table_page(doc)
        for i, h in enumerate([80, 140, 200, 110, 170]):
            page.draw_rect(fitz.Rect(120 + i * 60, 520 - h, 160 + i * 60, 520), color=(0, 0, 0), fill=(0.2, 0.4, 0.8))
        page.insert_text((120, 550), "Figure 2: Units sold per region.", fontsize=10)
        items = V.find_visuals(page, 1)
        self.assertEqual(sorted(i.kind for i in items), ["figure", "table"])
        fig = [i for i in items if i.kind == "figure"][0]
        self.assertTrue(fig.bbox[0] <= 120 and fig.bbox[2] >= 400 and fig.bbox[1] <= 320)
        self.assertTrue(fig.caption.startswith("Figure 2"))
        doc.close()

    def test_underlined_text_page_has_no_figure(self):
        """Underlines and rules are lines, not shapes: they never add up to a figure."""
        doc = fitz.open(); page = doc.new_page(width=595, height=842)
        for i in range(40):
            y = 60 + i * 18
            page.insert_text((50, y), "A line of ordinary body text with a link in it.", fontsize=10)
            page.draw_line((50, y + 2), (300, y + 2))
        self.assertEqual(V.find_visuals(page, 1), [])
        doc.close()

    def test_slide_is_read_as_one_whole_page(self):
        doc = fitz.open()
        items = V.find_visuals(_slide_page(doc), 1)
        self.assertEqual(len(items), 1)
        self.assertTrue(items[0].whole_page)
        doc.close()

    def test_scanned_page_has_no_figures(self):
        doc = fitz.open()
        self.assertEqual([i for i in V.find_visuals(_chart_page(doc), 1, is_scanned=True) if i.kind == "figure"], [])
        doc.close()

    def test_plain_text_page_has_nothing(self):
        doc = fitz.open(); page = doc.new_page()
        page.insert_text((50, 80), "Only words on this page.", fontsize=11)
        self.assertEqual(V.find_visuals(page, 1), [])
        doc.close()


def _fake_client(reply=None, error=None):
    client = mock.MagicMock()
    if error is not None:
        client.chat.completions.create.side_effect = error
    else:
        msg = mock.MagicMock(); msg.message.content = reply
        client.chat.completions.create.return_value = mock.MagicMock(choices=[msg])
    return client


class DescribeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="visuals-")
        self.pdf = os.path.join(self.tmp, "chart.pdf")
        doc = fitz.open(); _chart_page(doc); _table_page(doc); doc.save(self.pdf); doc.close()
        doc = fitz.open(self.pdf)
        self.items = [i for n, p in enumerate(doc) for i in V.find_visuals(p, n + 1)]
        doc.close()
        self._orig = (settings.VISION_MODEL, settings.MAX_VISION_FIGURES, settings.MAX_FIGURES)
        # a key of the test's own, so the real "daily limit" notice is never touched
        self._key = V.VISION_LIMIT_KEY
        V.VISION_LIMIT_KEY = f"test:vision:{uuid.uuid4().hex[:8]}"

    def tearDown(self):
        V.clear_vision_daily_limit()
        V.VISION_LIMIT_KEY = self._key
        settings.VISION_MODEL, settings.MAX_VISION_FIGURES, settings.MAX_FIGURES = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _describe(self, client, ocr="", **settings_over):
        for k, v in settings_over.items():
            setattr(settings, k, v)
        with mock.patch("groq.Groq", return_value=client), \
             mock.patch.object(V, "_ocr_text", return_value=ocr), \
             mock.patch("time.sleep"):
            return V.describe_figures(self.pdf, list(self.items), "chart.pdf")

    def test_image_model_description_is_used(self):
        client = _fake_client("<think>hmm</think>A bar chart of five regions; the third is highest at 200.")
        kept = self._describe(client)
        fig = [i for i in kept if i.kind == "figure"][0]
        self.assertEqual(fig.source, "vision")
        self.assertEqual(fig.text, "A bar chart of five regions; the third is highest at 200.")
        self.assertIn("[Figure on page 1] Figure 2", fig.chunk_text())
        self.assertEqual(len([i for i in kept if i.kind == "table"]), 1)   # tables pass through

    def test_decorative_pictures_are_dropped(self):
        kept = self._describe(_fake_client("DECORATIVE"))
        self.assertEqual([i for i in kept if i.kind == "figure"], [])

    def test_no_model_or_over_budget_falls_back_to_ocr(self):
        kept = self._describe(_fake_client("unused"), ocr="Region North South 120 140", VISION_MODEL="")
        fig = [i for i in kept if i.kind == "figure"][0]
        self.assertEqual(fig.source, "ocr")
        self.assertIn("120 140", fig.text)
        kept = self._describe(_fake_client("unused"), ocr="Region North South 120 140", MAX_VISION_FIGURES=0)
        self.assertEqual([i for i in kept if i.kind == "figure"][0].source, "ocr")

    def test_daily_limit_switches_the_model_off_and_uses_ocr(self):
        client = _fake_client(error=Exception("Rate limit reached ... tokens per day (TPD) ..."))
        kept = self._describe(client, ocr="Bars for five regions 80 140 200")
        self.assertEqual([i for i in kept if i.kind == "figure"][0].source, "ocr")

    def test_daily_limit_is_recorded_for_the_sidebar_notice(self):
        self.assertFalse(V.vision_limit_status()["daily_limit"])
        self._describe(_fake_client(error=Exception("429 ... requests per day (RPD): Limit 1000, Used 1000")),
                       ocr="Bars for five regions 80 140 200")
        status = V.vision_limit_status()
        self.assertTrue(status["daily_limit"])
        self.assertAlmostEqual(status["since"], time.time(), delta=60)
        ttl = V._redis().ttl(V.VISION_LIMIT_KEY)
        self.assertTrue(0 < ttl <= V.VISION_LIMIT_NOTICE_SECONDS)       # goes away by itself

    def test_a_described_picture_clears_the_notice(self):
        V.mark_vision_daily_limit()
        self._describe(_fake_client("A bar chart of five regions."))
        self.assertFalse(V.vision_limit_status()["daily_limit"])

    def test_a_per_minute_limit_is_not_a_daily_limit(self):
        client = _fake_client(error=Exception("429 rate_limit ... tokens per minute (TPM) ... try again in 90s."))
        self._describe(client, ocr="Bars for five regions 80 140 200")
        self.assertFalse(V.vision_limit_status()["daily_limit"])

    def test_redis_down_never_breaks_reading(self):
        with mock.patch.object(V, "_redis", side_effect=ConnectionError("redis down")):
            V.mark_vision_daily_limit(); V.clear_vision_daily_limit()
            self.assertEqual(V.vision_limit_status(), {"daily_limit": False, "since": None})
            kept = self._describe(_fake_client(error=Exception("tokens per day (TPD)")),
                                  ocr="Bars for five regions 80 140 200")
        self.assertEqual([i for i in kept if i.kind == "figure"][0].source, "ocr")

    def test_ai_status_reports_the_image_model(self):
        from fastapi.testclient import TestClient
        from app.main import app
        V.mark_vision_daily_limit()
        body = TestClient(app).get("/ai/status").json()
        self.assertTrue(body["vision"]["daily_limit"])
        self.assertIn("backup_active", body)                              # the old fields stay

    def test_per_minute_limit_is_waited_out(self):
        msg = mock.MagicMock(); msg.message.content = "A bar chart."
        client = mock.MagicMock()
        client.chat.completions.create.side_effect = [
            Exception("429 rate_limit ... input tokens per minute (ITPM) ... Please try again in 7.5s."),
            mock.MagicMock(choices=[msg])]
        kept = self._describe(client)
        self.assertEqual([i for i in kept if i.kind == "figure"][0].source, "vision")

    def test_figure_with_nothing_readable_and_no_caption_is_dropped(self):
        for item in self.items:
            item.caption = ""
        kept = self._describe(_fake_client("unused"), ocr="", VISION_MODEL="")
        self.assertEqual([i for i in kept if i.kind == "figure"], [])


class ChunkTests(unittest.TestCase):
    def test_visual_chunks_keep_text_whole_and_the_region(self):
        from app.ingestion.chunker import Chunker
        table = V.VisualItem(4, "table", (10, 20, 300, 200), "| A | B |\n|---|---|\n| 1 | 2 |", "Table 3: Totals")
        fig = V.VisualItem(5, "figure", (0, 0, 960, 540), "A flowchart with eight steps.", whole_page=True, source="vision")
        empty = V.VisualItem(6, "figure", (0, 0, 10, 10))
        chunks = Chunker().visual_chunks("d1", [table, fig, empty])
        self.assertEqual([c.section for c in chunks], ["table", "figure"])
        self.assertEqual(chunks[0].bbox, "10.0,20.0,300.0,200.0")
        self.assertIn("\n| 1 | 2 |", chunks[0].text)                       # rows kept on their own lines
        self.assertTrue(chunks[1].text.startswith("[Slide visual on page 5]"))
        self.assertEqual({c.level for c in chunks}, {3})


class ReadAgainTests(unittest.TestCase):
    """ "Read again" keeps good descriptions and replaces a weak one only with a better one."""

    def test_figure_quality(self):
        self.assertEqual(V.figure_quality("[Figure on page 2] Figure 2: Growth\nA bar chart of five regions."), "vision")
        self.assertEqual(V.figure_quality("[Figure on page 2]\nText in the figure: North 120 South 90"), "ocr")
        self.assertEqual(V.figure_quality("[Figure on page 2] Figure 2: Growth"), "caption")

    def test_same_region(self):
        self.assertTrue(V.same_region((100, 100, 300, 300), (102, 101, 301, 298)))
        self.assertFalse(V.same_region((100, 100, 300, 300), (100, 400, 300, 600)))

    def test_plan(self):
        from app.workers.tasks import plan_visual_upgrade
        good = mock.Mock(section="figure", page_number=1, bbox="100,100,300,300",
                         text="[Figure on page 1]\nA pie chart, 40% red.")
        weak = mock.Mock(section="figure", page_number=2, bbox="100,100,300,300",
                         text="[Figure on page 2]\nText in the figure: 10 20 30")
        old_table = mock.Mock(section="table", page_number=3, bbox="0,0,10,10", text="[Table on page 3]\n| old |")
        fresh = [V.VisualItem(1, "figure", (101, 99, 300, 301)),        # already described well
                 V.VisualItem(2, "figure", (100, 100, 299, 300)),       # weak before: read again
                 V.VisualItem(4, "figure", (50, 50, 200, 200)),         # new
                 V.VisualItem(3, "table", (0, 0, 10, 10), "| new |")]
        to_read, kept, tables_gone, new_tables = plan_visual_upgrade([good, weak, old_table], fresh)
        self.assertEqual([(f.page_number, old) for f, old in to_read], [(2, weak), (4, None)])
        self.assertEqual(kept, [good])
        self.assertEqual(tables_gone, [old_table])
        self.assertEqual([t.text for t in new_tables], ["| new |"])


class _ChartDocument(unittest.TestCase):
    """A real PDF with one chart, a real database and real indexes; the chart is stored weak."""

    def setUp(self):
        import uuid
        from app.storage import models
        from app.storage.db import SessionLocal
        self.models, self.SessionLocal = models, SessionLocal
        self.tmp = tempfile.mkdtemp(prefix="readagain-")
        self.pdf = os.path.join(self.tmp, "chart.pdf")
        doc = fitz.open(); _chart_page(doc); doc.save(self.pdf); doc.close()
        doc = fitz.open(self.pdf)
        self.fig = [i for i in V.find_visuals(doc[0], 1) if i.kind == "figure"][0]
        doc.close()
        self.pid = f"readagain-{uuid.uuid4().hex[:8]}"
        self.doc_id = str(uuid.uuid4())
        db = SessionLocal()
        db.add(models.Document(doc_id=self.doc_id, project_id=self.pid, filename="chart.pdf",
                               file_path=self.pdf, status="indexed", visuals="done"))
        db.commit(); db.close()
        # what an earlier reading stored: the chart read as text only (image model was out)
        self.fig.text, self.fig.source = "Text in the figure: 80 140 200 110 170", "ocr"
        self._store([self.fig])
        self.old_id = self._figure_chunks()[0].chunk_id

    def tearDown(self):
        from app.storage.bm25_store import bm25_store
        from app.storage.vector_store import vector_store
        db = self.SessionLocal()
        db.query(self.models.Chunk).filter_by(project_id=self.pid).delete()
        db.query(self.models.Document).filter_by(project_id=self.pid).delete()
        db.commit(); db.close()
        vector_store.delete_project(self.pid); bm25_store.delete_project(self.pid)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _store(self, items):
        from app.ingestion.chunker import Chunker
        from app.workers.tasks import _add_visual_chunks
        db = self.SessionLocal()
        _add_visual_chunks(db, self.pid, self.doc_id, Chunker().visual_chunks(self.doc_id, items))
        db.commit(); db.close()

    def _figure_chunks(self):
        db = self.SessionLocal()
        rows = db.query(self.models.Chunk).filter_by(doc_id=self.doc_id, section="figure").all()
        db.close()
        return rows



class ReadAgainJobTests(_ChartDocument):
    """The whole job on a real PDF, a real database and real indexes (the image model is faked)."""

    def _read_again(self, source, text):
        from app.workers import tasks

        def fake_describe(task, pdf_path, found, filename):
            for f in found:
                f.text, f.source = text, source
            return found

        db = self.SessionLocal()
        try:
            doc = db.query(self.models.Document).filter_by(doc_id=self.doc_id).first()
            with mock.patch.object(tasks, "_describe_visuals", side_effect=fake_describe) as described:
                result = tasks._improve_visuals(mock.Mock(), db, doc)
        finally:
            db.close()
        return result, described

    def test_a_better_description_replaces_the_weak_one(self):
        result, _ = self._read_again("vision", "A bar chart: the third region is highest at 200.")
        self.assertEqual((result["improved"], result["still_weak"], result["kept"]), (1, 0, 0))
        rows = self._figure_chunks()
        self.assertEqual(len(rows), 1)
        self.assertNotEqual(rows[0].chunk_id, self.old_id)
        self.assertEqual(V.figure_quality(rows[0].text), "vision")
        self.assertIsNotNone(rows[0].faiss_idx)                      # searchable

    def test_no_better_reading_keeps_the_old_one_untouched(self):
        """The image model is still out of requests: nothing may get worse."""
        result, _ = self._read_again("ocr", "Text in the figure: 80 140")
        self.assertEqual((result["improved"], result["still_weak"]), (0, 1))
        rows = self._figure_chunks()
        self.assertEqual([r.chunk_id for r in rows], [self.old_id])

    def test_a_good_description_is_never_read_again(self):
        self._read_again("vision", "A bar chart: the third region is highest at 200.")
        result, described = self._read_again("ocr", "Text in the figure: should not be used")
        self.assertEqual(described.call_args.args[2], [])            # nothing sent to the model
        self.assertEqual(result["kept"], 1)
        self.assertEqual(V.figure_quality(self._figure_chunks()[0].text), "vision")

    def test_documents_list_counts_weak_figures(self):
        from fastapi.testclient import TestClient
        from app.main import app
        docs = TestClient(app).get("/documents", params={"project_id": self.pid}).json()
        self.assertEqual(docs[0]["visuals_weak"], 1)
        self.assertFalse(docs[0]["visuals_stuck"])

    def test_starting_a_reading_records_when(self):
        """So the UI can offer "Try again" only when a reading has run far longer than normal."""
        from datetime import datetime
        from fastapi.testclient import TestClient
        from app.main import app
        from app.workers import tasks
        with mock.patch.object(tasks.read_visuals_task, "delay", return_value=mock.Mock(id="job")):
            r = TestClient(app).post(f"/documents/{self.doc_id}/visuals", params={"redo": "true"})
        self.assertEqual(r.json()["status"], "queued")
        db = self.SessionLocal()
        doc = db.query(self.models.Document).filter_by(doc_id=self.doc_id).first()
        self.assertEqual(doc.visuals, "running")
        self.assertLess((datetime.utcnow() - doc.visuals_started).total_seconds(), 60)
        db.close()
        docs = TestClient(app).get("/documents", params={"project_id": self.pid}).json()
        self.assertFalse(docs[0]["visuals_stuck"])                     # just started: no "Try again"


class NightlyChartTests(_ChartDocument):
    """The nightly job that describes weak charts properly, so nobody has to click the button."""

    def _nightly(self, source="vision", text="A bar chart: the third region is highest at 200.",
                 limit=None, describe=None):
        from app.workers import tasks

        def fake_describe(task, pdf_path, found, filename):
            for f in found:
                f.text, f.source = text, source
            return found

        with mock.patch.object(tasks, "_describe_visuals", side_effect=describe or fake_describe) as d, \
             mock.patch("app.ingestion.visuals.vision_limit_status",
                        return_value=limit or {"daily_limit": False, "since": None}):
            result = tasks.improve_weak_charts_task(project_ids=[self.pid])
        return result, d

    def _doc(self):
        db = self.SessionLocal()
        doc = db.query(self.models.Document).filter_by(doc_id=self.doc_id).first()
        db.close()
        return doc

    def test_finds_documents_with_weak_charts(self):
        from app.workers.tasks import docs_with_weak_charts
        db = self.SessionLocal()
        found = [(d.doc_id, n) for d, n in docs_with_weak_charts(db, [self.pid])]
        db.close()
        self.assertEqual(found, [(self.doc_id, 1)])

    def test_weak_chart_is_described_and_the_document_is_done(self):
        result, _ = self._nightly()
        self.assertEqual(result["documents"][0]["improved"], 1)
        self.assertEqual(V.figure_quality(self._figure_chunks()[0].text), "vision")
        self.assertEqual(self._doc().visuals, "done")

    def test_nothing_to_do_once_every_chart_is_good(self):
        self._nightly()
        result, described = self._nightly()
        self.assertEqual(result["documents"], [])
        described.assert_not_called()                               # no image-model requests spent

    def test_image_model_still_out_keeps_everything(self):
        result, _ = self._nightly(source="ocr", text="Text in the figure: 80")
        self.assertEqual(result["documents"][0]["still_weak"], 1)
        self.assertEqual([r.chunk_id for r in self._figure_chunks()], [self.old_id])
        self.assertEqual(self._doc().visuals, "done")

    def test_stops_when_the_daily_limit_is_reached_during_the_run(self):
        import time
        result, described = self._nightly(limit={"daily_limit": True, "since": time.time() + 5})
        described.assert_not_called()
        self.assertEqual(result["documents"], [])

    def test_an_old_daily_limit_notice_does_not_stop_it(self):
        """The limit noted yesterday may be over: try anyway (the model says if it is not)."""
        import time
        result, _ = self._nightly(limit={"daily_limit": True, "since": time.time() - 3600})
        self.assertEqual(result["documents"][0]["improved"], 1)

    def test_a_failure_never_leaves_the_document_running(self):
        def broken(*a, **k):
            raise RuntimeError("image model exploded")
        result, _ = self._nightly(describe=broken)
        self.assertEqual(result["documents"][0]["status"], "failed")
        self.assertEqual(self._doc().visuals, "done")
        self.assertEqual([r.chunk_id for r in self._figure_chunks()], [self.old_id])

    def test_a_document_being_read_right_now_is_skipped(self):
        db = self.SessionLocal()
        db.query(self.models.Document).filter_by(doc_id=self.doc_id).update({"visuals": "running"})
        db.commit(); db.close()
        result, described = self._nightly()
        self.assertEqual(result["documents"], [])
        described.assert_not_called()

    def test_it_is_on_the_nightly_timetable(self):
        from app.workers.celery_app import celery_app
        jobs = {v["task"] for v in celery_app.conf.beat_schedule.values()}
        self.assertIn("improve_weak_charts", jobs)


class StuckTests(unittest.TestCase):
    def test_only_a_long_running_reading_is_stuck(self):
        from datetime import datetime, timedelta
        from app.api.routes.documents import VISUALS_STUCK_MINUTES, visuals_stuck
        now = datetime(2026, 1, 1, 12, 0)
        self.assertFalse(visuals_stuck("running", now - timedelta(minutes=10), now))
        self.assertTrue(visuals_stuck("running", now - timedelta(minutes=VISUALS_STUCK_MINUTES + 1), now))
        self.assertTrue(visuals_stuck("running", None, now))           # started before times were kept
        self.assertFalse(visuals_stuck("done", now - timedelta(days=3), now))
        self.assertFalse(visuals_stuck(None, None, now))


if __name__ == "__main__":
    unittest.main(argv=["visuals"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
