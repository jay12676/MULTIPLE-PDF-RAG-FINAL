"""
Download a chat: every question with its answer, confidence and sources, as a Markdown file
or a PDF to send to someone.

The PDF uses the same answer rendering as the chat bubble (formatting.format_answer), so
lists, tables and formulas look the same; only the dark-theme colours are dropped for paper.
No Streamlit import here, so it can be unit-tested on its own.
"""
import html as _html
import io
import re
from datetime import datetime

try:                                         # the app runs from inside frontend/
    from formatting import format_answer, normalize_citations
except ImportError:                          # the tests import it as frontend.chat_export
    from frontend.formatting import format_answer, normalize_citations

_SECTION_NAMES = {"figure": "chart or figure", "table": "table"}


def _sources(meta: dict) -> list:
    """["[1] paper.pdf, page 5 (chart or figure)", ...] for one answer, numbered like the answer."""
    out, seen = [], set()
    for c in (meta or {}).get("citations") or []:
        number = c.get("number")
        if number in seen:
            continue
        seen.add(number)
        name = c.get("filename") or c.get("title") or "document"
        line = f"[{number}] {name}" if number is not None else name
        if c.get("page_number"):
            line += f", page {c['page_number']}"
        kind = _SECTION_NAMES.get(c.get("section") or "")
        if kind:
            line += f" ({kind})"
        out.append(line)
    return out


def _confidence(meta: dict) -> str:
    value = (meta or {}).get("confidence")
    if not isinstance(value, (int, float)):
        return ""
    return f"{round(value * 100)}%"


def _pairs(messages: list) -> list:
    """[(question, answer message or None)] in order; an answer with no question gets ""."""
    pairs, question = [], None
    for m in messages or []:
        if m.get("role") == "user":
            if question is not None:
                pairs.append((question, None))
            question = m.get("content") or ""
        elif m.get("role") == "assistant":
            pairs.append((question or "", m))
            question = None
    if question is not None:
        pairs.append((question, None))
    return pairs


def export_filename(title: str, ext: str) -> str:
    """A safe file name from the chat title: "documind-what-is-on-page-1.pdf"."""
    slug = re.sub(r"[^a-z0-9]+", "-", (title or "").lower()).strip("-")[:50].strip("-")
    return f"documind-{slug or 'chat'}.{ext}"


def _stamp(now) -> str:
    return (now or datetime.now()).strftime("%d %b %Y, %H:%M")


def chat_markdown(messages: list, title: str = "", project: str = "", now=None) -> str:
    lines = [f"# DocuMind chat: {title or 'Untitled'}", ""]
    lines.append(" · ".join(x for x in (f"Project: {project}" if project else "",
                                        f"Downloaded {_stamp(now)}") if x))
    for n, (question, answer) in enumerate(_pairs(messages), 1):
        lines += ["", "---", "", f"## {n}. {question.strip() or '(no question)'}", ""]
        if answer is None:
            lines.append("_No answer was saved for this question._")
            continue
        lines.append(normalize_citations(answer.get("content") or "").strip())
        meta = answer.get("meta") or {}
        scope = answer.get("scope") or []
        extra = []
        if _confidence(meta):
            extra.append(f"**Confidence:** {_confidence(meta)}")
        if scope:
            extra.append("**Asked about:** " + ", ".join(scope))
        if extra:
            lines += ["", " · ".join(extra)]
        sources = _sources(meta)
        if sources:
            lines += ["", "**Sources**", ""] + [f"- {s}" for s in sources]
    return "\n".join(lines).rstrip() + "\n"


# ── PDF ─────────────────────────────────────────────────────────────────────

_CSS = """
body { font-family: sans-serif; font-size: 10.5pt; color: #1a202c; line-height: 1.35; }
h1 { font-size: 17pt; color: #0b5c73; margin: 0 0 2pt 0; }
h2 { font-size: 12.5pt; color: #0b5c73; margin: 14pt 0 5pt 0; }
.stamp { color: #718096; font-size: 9pt; margin-bottom: 6pt; }
.meta { color: #4a5568; font-size: 9pt; margin-top: 5pt; }
.sources { color: #4a5568; font-size: 9pt; margin: 3pt 0 0 0; }
table { border-collapse: collapse; margin: 4pt 0; }
td, th { border: 1px solid #a0aec0; padding: 2pt 5pt; vertical-align: top; }
th { background-color: #edf2f7; }
sup { font-size: 7pt; }
hr { color: #cbd5e0; }
"""

_STYLE_ATTR = re.compile(r'\sstyle="[^"]*"')


def _answer_html(text: str) -> str:
    """The chat bubble's HTML, without its dark-theme inline colours."""
    return _STYLE_ATTR.sub("", format_answer(text or ""))


def chat_html(messages: list, title: str = "", project: str = "", now=None) -> str:
    esc = _html.escape
    parts = [f"<h1>DocuMind chat: {esc(title or 'Untitled')}</h1>"]
    parts.append('<div class="stamp">' + esc(" · ".join(
        x for x in (f"Project: {project}" if project else "", f"Downloaded {_stamp(now)}") if x)) + "</div>")
    for n, (question, answer) in enumerate(_pairs(messages), 1):
        parts.append("<hr>")
        parts.append(f"<h2>{n}. {esc(question.strip() or '(no question)')}</h2>")
        if answer is None:
            parts.append("<p><i>No answer was saved for this question.</i></p>")
            continue
        parts.append(_answer_html(answer.get("content") or ""))
        meta = answer.get("meta") or {}
        extra = []
        if _confidence(meta):
            extra.append(f"<b>Confidence:</b> {_confidence(meta)}")
        if answer.get("scope"):
            extra.append("<b>Asked about:</b> " + esc(", ".join(answer["scope"])))
        if extra:
            parts.append('<div class="meta">' + " · ".join(extra) + "</div>")
        sources = _sources(meta)
        if sources:
            parts.append('<div class="sources"><b>Sources</b><br>'
                         + "<br>".join(esc(s) for s in sources) + "</div>")
    return "<html><body>" + "".join(parts) + "</body></html>"


def chat_pdf(messages: list, title: str = "", project: str = "", now=None) -> bytes:
    """The chat as an A4 PDF (b"" if PyMuPDF is not installed)."""
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz
        except ImportError:
            return b""
    story = fitz.Story(html=chat_html(messages, title, project, now), user_css=_CSS)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    page = fitz.paper_rect("a4")
    area = page + (50, 50, -50, -50)
    more = 1
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(area)
        story.draw(device)
        writer.end_page()
    writer.close()
    # Symbols like ⫫ or α pull in whole fallback fonts (over 1 MB): keep only the letters used
    out = fitz.open("pdf", buf.getvalue())
    try:
        out.subset_fonts()
    except Exception:                    # older PyMuPDF / no fontTools: a bigger file, still fine
        pass
    out.set_metadata({"title": f"DocuMind chat: {title or 'Untitled'}", "creator": "DocuMind"})
    data = out.tobytes(garbage=3, deflate=True)
    out.close()
    return data
