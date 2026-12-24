"""
Tests for uploading Word, PowerPoint and text files (app/ingestion/convert.py and POST /upload).

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_convert.py

Files are made on the fly with python-docx / python-pptx; no AI is called.
"""
import io
import os
import shutil
import tempfile
import unittest
import uuid
from unittest import mock

import fitz

from app.config import settings
from app.ingestion import convert as C


def _png() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=300, height=200)
    page.draw_rect(fitz.Rect(20, 20, 280, 180), fill=(0.2, 0.5, 0.8))
    return page.get_pixmap().tobytes("png")


def _docx(paragraphs=40) -> bytes:
    from docx import Document
    from docx.shared import Inches
    d = Document()
    d.add_heading("Quarterly report", 0)
    d.add_heading("1. Sales", 1)
    p = d.add_paragraph("Sales grew by ")
    p.add_run("12 percent").bold = True
    p.add_run(" in the north region.")
    d.add_paragraph("First point", style="List Bullet")
    d.add_paragraph("Second point", style="List Bullet")
    t = d.add_table(rows=3, cols=3)
    for r, row in enumerate([["Region", "Q1", "Q2"], ["North", "120", "140"], ["South", "90", "75"]]):
        for c, v in enumerate(row):
            t.cell(r, c).text = v
    d.add_picture(io.BytesIO(_png()), width=Inches(3))
    d.add_paragraph("Figure 1: The blue box.", style="Caption")
    for i in range(paragraphs):
        d.add_paragraph(f"Filler paragraph {i} about the market and its growth over the years. " * 3)
    buf = io.BytesIO(); d.save(buf)
    return buf.getvalue()


def _pptx(full_slide=True) -> bytes:
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches
    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = "Climate study"
    s.placeholders[1].text = "Kick-off meeting"
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Findings"
    tf = s.placeholders[1].text_frame
    tf.text = "Temperature rises"
    para = tf.add_paragraph(); para.text = "by 1.2 degrees"; para.level = 1
    s.notes_slide.notes_text_frame.text = "Mention the 2019 data."
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = "Rainfall chart"
    cd = CategoryChartData(); cd.categories = ["2019", "2020", "2021"]
    cd.add_series("Rain (mm)", (820.5, 640, 910))
    s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(1.5), Inches(6), Inches(4), cd)
    s.shapes.add_picture(io.BytesIO(_png()), Inches(7), Inches(1.5), Inches(2.5))
    if full_slide:
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = "A very full slide"
        tf = s.placeholders[1].text_frame
        tf.text = "Line 0"
        for i in range(1, 45):
            tf.add_paragraph().text = f"Line {i} with some words"
    buf = io.BytesIO(); prs.save(buf)
    return buf.getvalue()


def _text(pdf: bytes) -> list:
    doc = fitz.open("pdf", pdf)
    return [p.get_text().replace("ﬀ", "ff").replace("ﬁ", "fi") for p in doc]


class KindTests(unittest.TestCase):

    def test_kind_by_name_and_by_content(self):
        self.assertEqual(C.kind_of("a.PDF"), ".pdf")
        self.assertEqual(C.kind_of("Report.DOCX"), ".docx")
        self.assertEqual(C.kind_of("deck.pptx"), ".pptx")
        self.assertEqual(C.kind_of("notes.txt"), ".txt")
        self.assertEqual(C.kind_of("readme.md"), ".md")
        self.assertEqual(C.kind_of("noname", b"%PDF-1.7 ..."), ".pdf")
        self.assertEqual(C.kind_of("photo.jpg", b"\xff\xd8"), "")

    def test_old_office_formats_get_a_clear_reason(self):
        self.assertIn("save it as .docx", C.unsupported_reason("old.doc"))
        self.assertIn("save it as .pptx", C.unsupported_reason("old.ppt"))
        self.assertIn("not a PDF", C.unsupported_reason("x.zip"))

    def test_title_drops_the_extension(self):
        self.assertEqual(C.title_of("Quarterly report.docx"), "Quarterly report")
        self.assertEqual(C.title_of("paper.pdf"), "paper")
        self.assertEqual(C.title_of("v1.2 final"), "v1.2 final")

    def test_pdf_is_returned_untouched(self):
        self.assertEqual(C.to_pdf(b"%PDF-1.4 abc", "a.pdf"), b"%PDF-1.4 abc")


class WordTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.pdf = C.to_pdf(_docx(), "report.docx")
        cls.pages = _text(cls.pdf)

    def test_text_headings_lists_and_table_in_order(self):
        first = self.pages[0]
        for part in ("Quarterly report", "1. Sales", "Sales grew by 12 percent in the north region.",
                     "First point", "Second point", "Region", "North", "140", "Figure 1: The blue box."):
            self.assertIn(part, first, part)
        self.assertLess(first.index("Quarterly report"), first.index("First point"))
        self.assertLess(first.index("South"), first.index("Figure 1"))

    def test_picture_is_kept(self):
        self.assertEqual(len(fitz.open("pdf", self.pdf)[0].get_images()), 1)

    def test_long_document_flows_over_pages(self):
        self.assertGreater(len(self.pages), 2)
        self.assertIn("Filler paragraph 39", "".join(self.pages))

    def test_table_is_found_as_a_table(self):
        from app.ingestion.visuals import find_visuals
        page = fitz.open("pdf", self.pdf)[0]
        kinds = [v.kind for v in find_visuals(page, 1)]
        self.assertIn("table", kinds)

    def test_damaged_file_is_a_clear_error(self):
        with self.assertRaises(C.ConvertError):
            C.to_pdf(b"PK\x03\x04 not really a docx", "broken.docx")


class PowerPointTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.pdf = C.to_pdf(_pptx(), "deck.pptx")
        cls.pages = _text(cls.pdf)

    def test_one_page_per_slide(self):
        self.assertEqual(len(self.pages), 4)
        self.assertIn("Climate study", self.pages[0])
        self.assertIn("Findings", self.pages[1])
        self.assertIn("Rainfall chart", self.pages[2])

    def test_pages_are_landscape_like_the_slides(self):
        page = fitz.open("pdf", self.pdf)[0]
        self.assertGreater(page.rect.width, page.rect.height)

    def test_bullets_and_speaker_notes(self):
        self.assertIn("by 1.2 degrees", self.pages[1])
        self.assertIn("Speaker notes: Mention the 2019 data.", self.pages[1])

    def test_chart_numbers_become_searchable_text(self):
        for part in ("Rain (mm)", "2019", "820.5", "910"):
            self.assertIn(part, self.pages[2], part)

    def test_picture_on_a_slide_is_kept(self):
        self.assertEqual(len(fitz.open("pdf", self.pdf)[2].get_images()), 1)

    def test_a_full_slide_is_shrunk_onto_its_own_page(self):
        self.assertIn("Line 44 with some words", self.pages[3])

    def test_slide_numbers_are_the_printed_page_numbers(self):
        """So "slide 3" finds PDF page 3 (app/ingestion/page_numbers.py)."""
        from app.ingestion.page_numbers import printed_numbers
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "deck.pdf")
            open(path, "wb").write(self.pdf)
            self.assertEqual(printed_numbers(path), {1: 1, 2: 2, 3: 3, 4: 4})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_every_slide_gets_its_own_search_chunk(self):
        """Short slides (title and a few lines) must not vanish into a neighbour's chunk."""
        from app.ingestion.chunker import Chunker
        from app.ingestion.pdf_parser import PDFParser
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "deck.pdf")
            open(path, "wb").write(self.pdf)
            chunks = Chunker().chunk_document("d", PDFParser().parse(path))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        pages = sorted({c.page_number for c in chunks if c.level == 3})
        self.assertEqual(pages, [1, 2, 3, 4])
        slide3 = [c.text for c in chunks if c.level == 3 and c.page_number == 3][0]
        self.assertIn("820.5", slide3)

    def test_empty_presentation_is_an_error(self):
        from pptx import Presentation
        buf = io.BytesIO(); Presentation().save(buf)
        with self.assertRaises(C.ConvertError):
            C.to_pdf(buf.getvalue(), "empty.pptx")


class TextTests(unittest.TestCase):

    def test_utf8_paragraphs(self):
        text = _text(C.to_pdf("Hello café ⫫\n\nSecond paragraph\nline two".encode("utf-8"), "n.txt"))[0]
        for part in ("Hello café ⫫", "Second paragraph", "line two"):
            self.assertIn(part, text)

    def test_windows_encoding(self):
        self.assertIn("café", _text(C.to_pdf("café".encode("cp1252"), "n.txt"))[0])

    def test_markdown_file_is_text(self):
        self.assertIn("# Title", _text(C.to_pdf(b"# Title\n\nBody", "readme.md"))[0])

    def test_html_in_a_text_file_stays_text(self):
        self.assertIn("<b>not bold</b>", _text(C.to_pdf(b"<b>not bold</b>", "n.txt"))[0])

    def test_empty_file_is_an_error(self):
        with self.assertRaises(C.ConvertError):
            C.to_pdf(b"  \n ", "empty.txt")


def _xlsx(rows_in_big_sheet=5) -> bytes:
    import datetime
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Region", "Q1", "Q2", "Updated"])
    ws.append(["North", 120, 140.5, datetime.datetime(2026, 3, 31)])
    ws.append(["South", 90, 75, datetime.date(2026, 4, 1)])
    ws.append([])                                           # an empty row in the middle
    ws.append(["Total", 210, 215.5, None])
    big = wb.create_sheet("Log")
    big.append(["Day", "Visitors"])
    for i in range(rows_in_big_sheet):
        big.append([f"day {i}", i * 10])
    wb.create_sheet("Empty")
    buf = io.BytesIO(); wb.save(buf)
    return buf.getvalue()


class SpreadsheetTests(unittest.TestCase):

    def test_every_sheet_with_its_name_and_values(self):
        pages = _text(C.to_pdf(_xlsx(), "sales.xlsx"))
        everything = "".join(pages)
        self.assertIn("Sheet: Sales", pages[0])
        for part in ("Region", "North", "140.5", "2026-03-31", "2026-04-01", "Total", "215.5"):
            self.assertIn(part, pages[0], part)
        self.assertIn("Sheet: Log", everything)
        self.assertNotIn("Sheet: Empty", everything)                 # an empty sheet is skipped

    def test_each_sheet_starts_on_its_own_page(self):
        pages = _text(C.to_pdf(_xlsx(), "sales.xlsx"))
        self.assertEqual(len(pages), 2)
        self.assertIn("Sheet: Log", pages[1])

    def test_pages_are_landscape(self):
        page = fitz.open("pdf", C.to_pdf(_xlsx(), "sales.xlsx"))[0]
        self.assertGreater(page.rect.width, page.rect.height)

    def test_big_sheet_is_cut_with_a_note(self):
        with mock.patch.object(C, "MAX_SHEET_ROWS", 50):
            everything = "".join(_text(C.to_pdf(_xlsx(rows_in_big_sheet=200), "big.xlsx")))
        self.assertIn("day 48", everything)
        self.assertNotIn("day 120", everything)
        self.assertIn("only the first 50 are read", everything)

    def test_sheet_is_found_as_a_table(self):
        from app.ingestion.visuals import find_visuals
        page = fitz.open("pdf", C.to_pdf(_xlsx(), "sales.xlsx"))[0]
        self.assertIn("table", [v.kind for v in find_visuals(page, 1)])

    def test_csv_with_commas_or_semicolons(self):
        for data in (b"name,score\nAsha,91\nRavi,78\n", b"name;score\nAsha;91\nRavi;78\n"):
            text = _text(C.to_pdf(data, "scores.csv"))[0]
            for part in ("name", "score", "Asha", "91", "Ravi"):
                self.assertIn(part, text, data)
            self.assertNotIn(";", text)

    def test_empty_spreadsheets_are_errors(self):
        import openpyxl
        buf = io.BytesIO(); openpyxl.Workbook().save(buf)
        for data, name in ((buf.getvalue(), "empty.xlsx"), (b"", "empty.csv"), (b",,\n,,", "blank.csv")):
            with self.assertRaises(C.ConvertError, msg=name):
                C.to_pdf(data, name)

    def test_old_xls_gets_a_clear_reason(self):
        self.assertEqual(C.kind_of("old.xls"), "")
        self.assertIn("save it as .xlsx", C.unsupported_reason("old.xls"))


class UploadTests(unittest.TestCase):
    """POST /upload with Word / PowerPoint / text files (the background job is faked)."""

    def setUp(self):
        from fastapi.testclient import TestClient
        from app.main import app
        from app.storage import models
        from app.storage.db import SessionLocal
        self.models, self.SessionLocal = models, SessionLocal
        self.client = TestClient(app)
        self.pid = f"convert-{uuid.uuid4().hex[:8]}"
        self._dir, self._orig = tempfile.mkdtemp(prefix="convert-"), settings.UPLOAD_DIR
        settings.UPLOAD_DIR = self._dir
        patcher = mock.patch("app.api.routes.upload.ingest_pdf.delay",
                             side_effect=lambda *a, **k: mock.Mock(id=str(uuid.uuid4())))
        self.delay = patcher.start(); self.addCleanup(patcher.stop)

    def tearDown(self):
        settings.UPLOAD_DIR = self._orig
        db = self.SessionLocal()
        db.query(self.models.Document).filter_by(project_id=self.pid).delete()
        db.commit(); db.close()
        shutil.rmtree(self._dir, ignore_errors=True)

    def post(self, files):
        # the app labels every file application/pdf: the type must come from the name and bytes
        return self.client.post("/upload", data={"project_id": self.pid},
                                files=[("files", (n, io.BytesIO(b), "application/pdf")) for n, b in files])

    def _doc(self, filename):
        db = self.SessionLocal()
        d = db.query(self.models.Document).filter_by(project_id=self.pid, filename=filename).first()
        db.close()
        return d

    def test_word_powerpoint_and_text_are_stored_as_pdf(self):
        r = self.post([("report.docx", _docx(3)), ("deck.pptx", _pptx(False)), ("notes.txt", b"Hello")]).json()
        self.assertEqual(len(r["accepted"]), 3, r)
        for name, title in (("report.docx", "report"), ("deck.pptx", "deck"), ("notes.txt", "notes")):
            d = self._doc(name)
            self.assertEqual(d.title, title)
            self.assertTrue(d.file_path.endswith(".pdf"))
            with open(d.file_path, "rb") as f:
                self.assertEqual(f.read(5), b"%PDF-")
        self.assertEqual(fitz.open(self._doc("deck.pptx").file_path).page_count, 3)
        self.assertEqual(self.delay.call_count, 3)

    def test_excel_and_csv_are_stored_as_pdf(self):
        r = self.post([("sales.xlsx", _xlsx()), ("scores.csv", b"name,score\nAsha,91\n"),
                       ("old.xls", b"\xd0\xcf\x11\xe0")]).json()
        self.assertEqual(sorted(a["filename"] for a in r["accepted"]), ["sales.xlsx", "scores.csv"])
        self.assertEqual(self._doc("sales.xlsx").title, "sales")
        self.assertIn("save it as .xlsx", r["rejected_why"]["old.xls"])
        with open(self._doc("scores.csv").file_path, "rb") as f:
            self.assertEqual(f.read(5), b"%PDF-")

    def test_same_word_file_twice_is_a_duplicate(self):
        data = _docx(3)
        self.post([("report.docx", data)])
        r = self.post([("report copy.docx", data)]).json()
        self.assertEqual(r["accepted"], [])
        self.assertEqual(r["duplicates"][0]["duplicate_of"], "report.docx")

    def test_unusable_files_are_rejected_with_a_reason(self):
        r = self.post([("old.doc", b"\xd0\xcf\x11\xe0"), ("broken.docx", b"PK nope"),
                       ("fake.pdf", b"hello"), ("ok.txt", b"fine")]).json()
        self.assertEqual(len(r["accepted"]), 1)
        self.assertEqual(sorted(r["rejected"]), ["broken.docx", "fake.pdf", "old.doc"])
        self.assertIn("save it as .docx", r["rejected_why"]["old.doc"])
        self.assertIn("could not read", r["rejected_why"]["broken.docx"])
        self.assertIn("not really a PDF", r["rejected_why"]["fake.pdf"])

    def test_nothing_usable_is_a_400_with_the_reasons(self):
        r = self.post([("old.ppt", b"\xd0\xcf")])
        self.assertEqual(r.status_code, 400)
        self.assertIn("old.ppt: old .ppt format", r.json()["detail"])


if __name__ == "__main__":
    unittest.main()
