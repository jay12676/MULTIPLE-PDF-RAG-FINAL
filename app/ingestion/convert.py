"""
Word (.docx), PowerPoint (.pptx) and text (.txt, .md) files are turned into a PDF when they
are uploaded, so everything after that (reading, search, page view, charts, page and slide
questions) works exactly as for a PDF.

  .docx  headings, paragraphs (bold and italic kept), bullet lists, tables and pictures, in
         the document's order
  .pptx  one PDF page per slide, so "slide 7" is PDF page 7 and printed number 7: the title,
         text (with bullet levels), tables, pictures, the data of charts as a table, and the
         speaker notes; a slide with a lot on it is shrunk to fit its page
  .txt   the text, paragraph by paragraph (UTF-8, else Windows-1252)
  .xlsx  one or more pages per sheet, each sheet a table with its name as the heading (the
         values Excel last calculated, not the formulas); at most MAX_SHEET_ROWS rows a sheet
  .csv   the same, as one sheet (comma, semicolon or tab, found by itself)

Old binary .doc, .ppt and .xls files are not supported: save them as .docx / .pptx / .xlsx first.
"""
import html
import io
import os
import re

import fitz

SUPPORTED = (".pdf", ".docx", ".pptx", ".txt", ".md", ".xlsx", ".csv")
LEGACY = {".doc": ".docx", ".ppt": ".pptx", ".xls": ".xlsx"}
MAX_SHEET_ROWS = 3000          # rows kept per sheet (a bigger one says how many were left out)
MAX_SHEET_COLS = 40

A4 = fitz.paper_rect("a4")
MARGIN = 54

_CSS = """
body { font-family: sans-serif; font-size: 11pt; line-height: 1.35; color: #111; }
h1 { font-size: 18pt; margin: 6pt 0 6pt 0; }
h2 { font-size: 14.5pt; margin: 10pt 0 4pt 0; }
h3 { font-size: 12.5pt; margin: 8pt 0 3pt 0; }
p { margin: 0 0 6pt 0; }
ul { margin: 0 0 6pt 0; }
table { border-collapse: collapse; margin: 6pt 0; }
td, th { border: 1px solid #666; padding: 2pt 5pt; vertical-align: top; }
th { background-color: #e8e8e8; }
.notes { font-size: 9pt; color: #444; margin-top: 8pt; }
.caption { font-size: 9.5pt; color: #333; }
"""


class ConvertError(Exception):
    """The file could not be read (damaged, password-protected or not what its name says)."""


def kind_of(filename: str, content: bytes = b"") -> str:
    """".pdf", ".docx", ".pptx", ".txt", ".md", or "" when the file is not supported."""
    ext = os.path.splitext((filename or "").lower())[1]
    if ext in SUPPORTED:
        return ext
    if content[:5] == b"%PDF-":                  # a PDF without the .pdf name
        return ".pdf"
    return ""


def unsupported_reason(filename: str) -> str:
    ext = os.path.splitext((filename or "").lower())[1]
    if ext in LEGACY:
        return f"old {ext} format: save it as {LEGACY[ext]} and upload that"
    return "not a PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), CSV or text file"


def title_of(filename: str) -> str:
    """The file name without its extension, for the document's title."""
    base = filename or ""
    root, ext = os.path.splitext(base)
    return root if ext.lower() in SUPPORTED else base


def to_pdf(content: bytes, filename: str) -> bytes:
    """The file as PDF bytes (a PDF is returned as it is). Raises ConvertError."""
    kind = kind_of(filename, content)
    if kind == ".pdf":
        return content
    try:
        if kind in (".txt", ".md"):
            return _text_pdf(content)
        if kind == ".docx":
            return _docx_pdf(content)
        if kind == ".pptx":
            return _pptx_pdf(content)
        if kind == ".xlsx":
            return _xlsx_pdf(content)
        if kind == ".csv":
            return _csv_pdf(content)
    except ConvertError:
        raise
    except Exception as e:
        raise ConvertError(f"could not read this {kind} file ({type(e).__name__})") from e
    raise ConvertError(unsupported_reason(filename))


# ── shared ──────────────────────────────────────────────────────────────────

def _flow_pdf(body_html: str, archive=None) -> bytes:
    """HTML flowed over as many A4 pages as it needs."""
    story = fitz.Story(html=f"<html><body>{body_html}</body></html>", user_css=_CSS, archive=archive)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    area = A4 + (MARGIN, MARGIN, -MARGIN, -MARGIN)
    more, pages = 1, 0
    while more:
        device = writer.begin_page(A4)
        more, _ = story.place(area)
        story.draw(device)
        writer.end_page()
        pages += 1
        if pages > 3000:
            break
    writer.close()
    return _finish(buf.getvalue())


def _finish(data: bytes) -> bytes:
    """Fonts cut down to the letters used (symbols pull in big fallback fonts)."""
    doc = fitz.open("pdf", data)
    try:
        doc.subset_fonts()
    except Exception:
        pass
    out = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return out


def _esc(text: str) -> str:
    return html.escape(text or "", quote=False)


def _image_html(archive_items: dict, blob: bytes, ext: str, max_width: float) -> str:
    """An <img> for a picture blob, at most max_width points wide."""
    try:
        pix = fitz.Pixmap(blob)
        w, h = pix.width, pix.height
    except Exception:
        return ""                                   # a format MuPDF cannot show (e.g. EMF)
    if w < 8 or h < 8:
        return ""
    name = f"img{len(archive_items)}.{ext or 'png'}"
    archive_items[name] = blob
    width = min(max_width, w * 0.75)                # pixels at 96 dpi -> points
    return f'<img src="{name}" width="{int(width)}"/>'


def _archive(items: dict):
    if not items:
        return None
    arch = fitz.Archive()
    for name, blob in items.items():
        arch.add(blob, name)
    return arch


# ── text ────────────────────────────────────────────────────────────────────

def _decode(content: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1")


def _text_pdf(content: bytes) -> bytes:
    text = _decode(content).replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise ConvertError("the file is empty")
    parts = []
    for block in re.split(r"\n\s*\n", text):
        if block.strip():
            parts.append("<p>" + "<br/>".join(_esc(line) for line in block.split("\n")) + "</p>")
    return _flow_pdf("".join(parts))


# ── Word ────────────────────────────────────────────────────────────────────

_NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def _runs_html(paragraph) -> str:
    out = []
    for run in paragraph.runs:
        t = _esc(run.text)
        if not t:
            continue
        if run.bold:
            t = f"<b>{t}</b>"
        if run.italic:
            t = f"<i>{t}</i>"
        out.append(t)
    return "".join(out) or _esc(paragraph.text)


def _paragraph_images(paragraph, part, items: dict, max_width: float) -> str:
    imgs = []
    for blip in paragraph._p.findall(".//a:blip", _NS):
        rid = blip.get(f"{{{_NS['r']}}}embed")
        target = part.related_parts.get(rid) if rid else None
        if target is None:
            continue
        ext = os.path.splitext(getattr(target, "partname", "") or "")[1].lstrip(".").lower()
        imgs.append(_image_html(items, target.blob, ext, max_width))
    return "".join(i for i in imgs if i)


def _table_html(rows: list) -> str:
    """rows: [[cell text, ...], ...]; the first row is the header."""
    rows = [r for r in rows if any((c or "").strip() for c in r)]
    if not rows:
        return ""
    out = ["<table>"]
    for n, row in enumerate(rows):
        tag = "th" if n == 0 and len(rows) > 1 else "td"
        out.append("<tr>" + "".join(f"<{tag}>{_esc(c)}</{tag}>" for c in row) + "</tr>")
    out.append("</table>")
    return "".join(out)


def _docx_pdf(content: bytes) -> bytes:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(io.BytesIO(content))
    part = document.part
    items: dict = {}
    width = A4.width - 2 * MARGIN
    parts, in_list = [], False

    def close_list():
        nonlocal in_list
        if in_list:
            parts.append("</ul>")
            in_list = False

    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, document)
            style = (p.style.name if p.style is not None else "") or ""
            images = _paragraph_images(p, part, items, width)
            text = _runs_html(p)
            is_list = (style.lower().startswith("list") or
                       child.find(".//w:numPr", _NS) is not None)
            if is_list and text.strip():
                if not in_list:
                    parts.append("<ul>")
                    in_list = True
                parts.append(f"<li>{text}</li>")
            else:
                close_list()
                level = re.match(r"heading (\d)", style.lower())
                if style.lower() == "title":
                    parts.append(f"<h1>{text}</h1>")
                elif level and text.strip():
                    parts.append(f"<h{min(3, int(level.group(1)))}>{text}</h{min(3, int(level.group(1)))}>")
                elif style.lower() == "caption" and text.strip():
                    parts.append(f'<p class="caption">{text}</p>')
                elif text.strip():
                    parts.append(f"<p>{text}</p>")
            if images:
                close_list()
                parts.append(f"<p>{images}</p>")
        elif tag == "tbl":
            close_list()
            table = Table(child, document)
            parts.append(_table_html([[cell.text for cell in row.cells] for row in table.rows]))
    close_list()
    if not "".join(parts).strip():
        raise ConvertError("the document has no text or pictures")
    return _flow_pdf("".join(parts), _archive(items))


# ── PowerPoint ──────────────────────────────────────────────────────────────

def _shape_html(shape, items: dict, max_width: float) -> str:
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    out = []
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for s in _in_reading_order(shape.shapes):
            out.append(_shape_html(s, items, max_width))
        return "".join(out)
    if getattr(shape, "has_table", False) and shape.has_table:
        return _table_html([[c.text for c in row.cells] for row in shape.table.rows])
    if getattr(shape, "has_chart", False) and shape.has_chart:
        return _chart_html(shape.chart)
    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE or hasattr(shape, "image"):
        try:
            img = shape.image
            pic_w = min(max_width, (shape.width or 0) / 12700 or max_width)
            return _image_html(items, img.blob, img.ext, pic_w)
        except Exception:
            return ""
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        bullets = []
        for p in shape.text_frame.paragraphs:
            text = "".join(_esc(r.text) if not r.font.bold else f"<b>{_esc(r.text)}</b>" for r in p.runs)
            if text.strip():
                indent = 14 * (p.level or 0)
                bullets.append(f'<p style="margin-left:{indent}pt">{text}</p>')
        return "".join(bullets)
    return ""


def _chart_html(chart) -> str:
    """A chart's data as a table, so its numbers are searchable."""
    try:
        title = chart.chart_title.text_frame.text if chart.has_title else ""
    except Exception:
        title = ""
    try:
        plot = chart.plots[0]
        categories = [str(c) for c in plot.categories]
        series = list(plot.series)
        rows = [["Category"] + [s.name or f"Series {i + 1}" for i, s in enumerate(series)]]
        for i, cat in enumerate(categories):
            rows.append([cat] + [_num(s.values[i]) if i < len(s.values) else "" for s in series])
        table = _table_html(rows)
    except Exception:
        table = ""
    head = f'<p class="caption"><b>Chart{": " + _esc(title) if title else ""}</b></p>'
    return head + table


def _num(v) -> str:
    if v is None:
        return ""
    return f"{v:g}" if isinstance(v, float) else str(v)


def _in_reading_order(shapes) -> list:
    return sorted(shapes, key=lambda s: ((s.top or 0) // 20000, s.left or 0))


def _pptx_pdf(content: bytes) -> bytes:
    from pptx import Presentation
    prs = Presentation(io.BytesIO(content))
    page = fitz.Rect(0, 0, (prs.slide_width or 9144000) / 12700, (prs.slide_height or 5143500) / 12700)
    area_w, area_h = page.width - 2 * 36, page.height - 2 * 30 - 14
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    slides = list(prs.slides)
    if not slides:
        raise ConvertError("the presentation has no slides")
    for number, slide in enumerate(slides, 1):
        items: dict = {}
        title_shape = slide.shapes.title
        parts = []
        if title_shape is not None and title_shape.text_frame.text.strip():
            parts.append(f"<h1>{_esc(title_shape.text_frame.text)}</h1>")
        for shape in _in_reading_order(slide.shapes):
            if title_shape is not None and shape.shape_id == title_shape.shape_id:
                continue
            parts.append(_shape_html(shape, items, area_w))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text if slide.notes_slide.notes_text_frame else ""
            if notes.strip():
                parts.append(f'<div class="notes"><b>Speaker notes:</b> {_esc(notes)}</div>')
        body = "".join(parts) or "<p></p>"

        # shrink a full slide until it fits its one page (slide N must stay PDF page N)
        device = writer.begin_page(page)
        for scale in (1.0, 0.85, 0.7, 0.58, 0.48, 0.4, 0.33, 0.27):
            story = fitz.Story(html=f"<html><body>{body}</body></html>", user_css=_CSS,
                               archive=_archive(items))
            more, _ = story.place(fitz.Rect(0, 0, area_w / scale, area_h / scale))
            if not more:
                break
        story.draw(device, fitz.Matrix(scale, scale) * fitz.Matrix(1, 0, 0, 1, 36, 30))
        writer.end_page()
    writer.close()

    # the slide number in the bottom corner, like a printed page number
    doc = fitz.open("pdf", buf.getvalue())
    for number, pdf_page in enumerate(doc, 1):
        r = pdf_page.rect
        pdf_page.insert_text((r.width - 36, r.height - 14), str(number), fontsize=9, color=(0.4, 0.4, 0.4))
    data = doc.tobytes()
    doc.close()
    return _finish(data)


# ── Excel and CSV ───────────────────────────────────────────────────────────

_SHEET_CSS = _CSS + """
body { font-size: 9pt; }
td, th { padding: 1pt 4pt; }
.more { color: #555; font-size: 8.5pt; }
"""
LANDSCAPE = fitz.Rect(0, 0, A4.height, A4.width)


def _cell(v) -> str:
    """A cell value as text: 1250.0 -> 1250, dates without a midnight time."""
    import datetime
    if v is None:
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, float):
        return f"{v:.10g}"
    if isinstance(v, datetime.datetime):
        return v.date().isoformat() if v.time() == datetime.time(0) else v.isoformat(sep=" ", timespec="minutes")
    if isinstance(v, (datetime.date, datetime.time)):
        return v.isoformat()
    return str(v).strip()


def _trim(rows: list) -> tuple:
    """Rows without empty rows and empty trailing columns, at most MAX_SHEET_ROWS; (rows, dropped)."""
    rows = [[_cell(v) for v in r[:MAX_SHEET_COLS]] for r in rows]
    rows = [r for r in rows if any(c for c in r)]
    width = max((max((i + 1 for i, c in enumerate(r) if c), default=0) for r in rows), default=0)
    rows = [r[:width] + [""] * (width - len(r[:width])) for r in rows]
    dropped = max(0, len(rows) - MAX_SHEET_ROWS)
    return rows[:MAX_SHEET_ROWS], dropped


def _sheets_pdf(sheets: list) -> bytes:
    """[(sheet name, rows)] -> a landscape PDF, every sheet starting on a new page."""
    kept = []
    for name, rows in sheets:
        rows, dropped = _trim(rows)
        if rows:
            kept.append((name, rows, dropped))
    if not kept:
        raise ConvertError("the spreadsheet has no data")
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    area = LANDSCAPE + (36, 36, -36, -36)
    for name, rows, dropped in kept:
        body = f"<h2>Sheet: {_esc(name)}</h2>" + _table_html(rows)
        if dropped:
            body += (f'<p class="more">This sheet has more rows: only the first {MAX_SHEET_ROWS} '
                     f'are read.</p>')
        story = fitz.Story(html=f"<html><body>{body}</body></html>", user_css=_SHEET_CSS)
        more = 1
        while more:
            device = writer.begin_page(LANDSCAPE)
            more, _ = story.place(area)
            story.draw(device)
            writer.end_page()
    writer.close()
    return _finish(buf.getvalue())


def _xlsx_pdf(content: bytes) -> bytes:
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    try:
        sheets = []
        for ws in wb.worksheets:
            rows = []
            for row in ws.iter_rows(values_only=True):
                rows.append(list(row))
                if len(rows) > MAX_SHEET_ROWS * 2:          # plenty, even after empty rows go
                    break
            sheets.append((ws.title, rows))
    finally:
        wb.close()
    return _sheets_pdf(sheets)


def _csv_pdf(content: bytes) -> bytes:
    import csv
    text = _decode(content)
    if not text.strip():
        raise ConvertError("the file is empty")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    return _sheets_pdf([("data", rows)])
