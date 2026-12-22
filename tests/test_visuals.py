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
import unittest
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

    def tearDown(self):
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


if __name__ == "__main__":
    unittest.main(argv=["visuals"], verbosity=1, exit=False)
