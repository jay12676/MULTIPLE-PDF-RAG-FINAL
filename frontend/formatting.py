"""
Turn the model's answer text into safe HTML for the chat bubble.

The model writes light markdown and LaTeX (`*italic*`, `* bullets`, `\\(a \\perp b\\)`).
Streamlit shows that text as-is inside our own HTML bubble, so without this the user
sees raw asterisks and backslashes. This module renders:

    **bold**  *italic*  `code`  # headings  - / * / 1. lists (nested)
    \\( inline math \\) and \\[ display math \\]  (as readable text, not LaTeX)
    $inline math$ and $$display math$$          (money like "$5 and $10" is left alone)
    [1] [2, 3] citation markers (small superscripts that match the source cards)

Everything is HTML-escaped FIRST, so text from the model or from a PDF can never
inject markup. The result is ONE line with no blank lines and no indentation, because
Streamlit's markdown parser ends an HTML block at a blank line.

No Streamlit import here, so it can be unit-tested on its own.
"""
import html
import re

# ── LaTeX -> readable text ──────────────────────────────────────────────────

_SYMBOLS = {
    # order matters: longer names first (handled by sorting below)
    "rightarrow": "→", "to": "→", "leftarrow": "←", "leftrightarrow": "↔",
    "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔",
    "mid": "∣", "perp": "⊥", "in": "∈", "notin": "∉", "times": "×", "cdot": "·",
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠",
    "approx": "≈", "sim": "∼", "equiv": "≡", "propto": "∝", "pm": "±",
    "sum": "Σ", "prod": "Π", "int": "∫", "infty": "∞", "emptyset": "∅", "partial": "∂",
    "cup": "∪", "cap": "∩", "subset": "⊂", "subseteq": "⊆", "supset": "⊃",
    "forall": "∀", "exists": "∃", "land": "∧", "wedge": "∧", "lor": "∨", "vee": "∨",
    "neg": "¬", "lnot": "¬", "ldots": "…", "dots": "…", "cdots": "…", "ell": "ℓ",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π",
    "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "varphi": "φ", "psi": "ψ",
    "omega": "ω", "eta": "η", "kappa": "κ", "nu": "ν", "xi": "ξ", "zeta": "ζ",
    "Delta": "Δ", "Sigma": "Σ", "Omega": "Ω", "Theta": "Θ", "Phi": "Φ", "Gamma": "Γ",
    "Lambda": "Λ", "Pi": "Π", "Psi": "Ψ",
}
_SYMBOL_RE = re.compile(r"\\(" + "|".join(sorted(_SYMBOLS, key=len, reverse=True)) + r")(?![A-Za-z])")

_WRAPPERS = re.compile(
    r"\\(?:text|textbf|textit|mathrm|mathbf|mathit|mathcal|mathbb|mathsf|operatorname|boldsymbol|bm)\s*\{([^{}]*)\}"
)
_FRAC   = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_SUB_B  = re.compile(r"_\{([^{}]*)\}")
_SUP_B  = re.compile(r"\^\{([^{}]*)\}")
_SUB_1  = re.compile(r"_([A-Za-z0-9])")
_SUP_1  = re.compile(r"\^([A-Za-z0-9*'])")
_SUP_STAR = re.compile(r"\^\*")
# arrows and relations read best with one space on each side ("i → m ← j", "a ⫫ b ∣ S")
_RELATIONS = re.compile(r"\s*([→←↔⇒⇐⇔≤≥≠≈∼≡∝∈∉⊂⊆⊃⊥⫫∣])\s*")


def _frac_part(x: str) -> str:
    """Parenthesise a fraction part only when it is more than a single token."""
    return x if re.fullmatch(r"[A-Za-z0-9]+", x) else f"({x})"


def _tex_to_html(tex: str) -> str:
    """Best-effort readable rendering of a LaTeX fragment (already HTML-escaped)."""
    t = tex.strip()
    t = t.replace("\\perp\\!\\!\\!\\perp", "⫫").replace("\\perp \\!\\!\\! \\perp", "⫫")
    t = _WRAPPERS.sub(r"\1", t)
    t = _FRAC.sub(lambda m: f"{_frac_part(m.group(1))}/{_frac_part(m.group(2))}", t)
    t = _SYMBOL_RE.sub(lambda m: _SYMBOLS[m.group(1)], t)
    t = _RELATIONS.sub(r" \1 ", t)
    t = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\b\s*", "", t)
    t = re.sub(r"\\!", "", t)                        # negative thin space: nothing to show
    t = re.sub(r"\\[,;: ]", " ", t)                  # other spacing commands: one space
    t = t.replace("\\{", "{").replace("\\}", "}").replace("\\\\", " ")
    t = _SUP_STAR.sub("<sup>*</sup>", t)
    t = _SUB_B.sub(r"<sub>\1</sub>", t)
    t = _SUP_B.sub(r"<sup>\1</sup>", t)
    t = _SUB_1.sub(r"<sub>\1</sub>", t)
    t = _SUP_1.sub(r"<sup>\1</sup>", t)
    t = re.sub(r"\\([A-Za-z]+)", r"\1", t)          # unknown macro: keep its name, drop the backslash
    t = t.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", t).strip()


_MATH = re.compile(r"\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)

# The other common way to write math: $X^{1}$ inline and $$...$$ on its own.
# A dollar sign is also money ("$5 and $10"), so $...$ counts as math only when
# no space touches the inside of the dollars, no letter or digit touches the
# outside, and the inside looks like a formula.
_DOLLAR_BLOCK  = re.compile(r"\$\$(.+?)\$\$", re.S)
_DOLLAR_INLINE = re.compile(r"(?<![\\$\w])\$(?![\s$])([^$\n]{1,120}?)(?<![\s\\])\$(?![\w$])")
_LOOKS_MATH    = re.compile(r"[\\^_{}=|]|&lt;|&gt;")        # the text is HTML-escaped by now
# t, t-2, X, x+1, i, j; models often write the minus as a non-breaking hyphen (‑), dash or −
_SHORT_TERM    = re.compile(r"[A-Za-z](?:\s*[-‐‑–−+*/,]\s*[A-Za-z0-9]{1,3})*")


def _is_dollar_math(inner: str) -> bool:
    if inner[:1].isdigit():                       # $5$ or $5,000 ... is money
        return False
    return bool(_LOOKS_MATH.search(inner) or _SHORT_TERM.fullmatch(inner))

_MATH_OPEN  = '<span style="font-family:Georgia,\'Times New Roman\',serif;font-style:italic;color:#E2E8F0;">'
_MATH_CLOSE = "</span>"

# private-use characters mark a protected span so the markdown rules never touch it
_PH_OPEN, _PH_CLOSE = "\ue000", "\ue001"

# ── inline markdown ─────────────────────────────────────────────────────────

_BOLD      = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_ITALIC    = re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])")
_CODE      = re.compile(r"`([^`\n]+)`")
_CITE      = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
_STRAY_OPEN  = re.compile(r"(?<![\w*])\*+(?=\w)")      # *word   (unmatched opener)
_STRAY_CLOSE = re.compile(r"(?<=\w)\*+(?![\w*])")      # word*   (unmatched closer)

_CITE_HTML = r'<sup style="color:#00D4FF;font-weight:700;">[\1]</sup>'


def _inline(text: str) -> str:
    text = _CODE.sub(r'<code style="background:#0F1320;padding:1px 5px;border-radius:4px;">\1</code>', text)
    text = _BOLD.sub(r"<b>\1</b>", text)
    text = _ITALIC.sub(r"<i>\1</i>", text)
    text = _CITE.sub(_CITE_HTML, text)
    # whatever asterisks are left are unmatched emphasis markers, not content
    text = _STRAY_OPEN.sub("", text)
    text = _STRAY_CLOSE.sub("", text)
    return text


# ── block structure ─────────────────────────────────────────────────────────

_BULLET   = re.compile(r"^(\s*)[*\-•]\s+(.*)$")
_NUMBERED = re.compile(r"^(\s*)(\d{1,3})[.)]\s+(.*)$")
_HEADING  = re.compile(r"^\s*#{1,6}\s+(.*)$")

_UL_OPEN = '<ul style="margin:4px 0 6px 0;padding-left:20px;">'
_OL_OPEN = '<ol style="margin:4px 0 6px 0;padding-left:22px;"{start}>'
_LI_OPEN = '<li style="margin:2px 0;">'


_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_TD = 'style="border:1px solid #2D3748;padding:6px 10px;vertical-align:top;text-align:left;"'


def _is_table_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.count("|") >= 2


def _table_html(rows: list) -> str:
    """Markdown table lines -> an HTML table (first row is the header when a --- row follows it)."""
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    has_header = len(rows) > 1 and bool(_TABLE_SEP.match(rows[1]))
    body = [c for i, c in enumerate(cells) if not (_TABLE_SEP.match(rows[i]) and i > 0)]
    width = max(len(r) for r in body)
    parts = ['<table style="border-collapse:collapse;margin:8px 0 10px 0;width:100%;font-size:0.92em;">']
    for n, row in enumerate(body):
        row = row + [""] * (width - len(row))
        if n == 0 and has_header:
            parts.append("<tr>" + "".join(
                f'<th {_TD[:-1]}background:#1A2535;color:#00D4FF;">{_inline(c)}</th>' for c in row) + "</tr>")
        else:
            parts.append("<tr>" + "".join(f"<td {_TD}>{_inline(c)}</td>" for c in row) + "</tr>")
    parts.append("</table>")
    return "".join(parts)


# Some models cite as 【2】 or 【2†L4-L9】; show those like [2].
_ODD_CITE = re.compile(r"【\s*(\d{1,2}(?:\s*[,，]\s*\d{1,2})*)[^】\n]{0,40}】")


def normalize_citations(text: str) -> str:
    return _ODD_CITE.sub(lambda m: "[" + re.sub(r"\s*[,，]\s*", ", ", m.group(1)) + "]", text or "")


def format_answer(text: str) -> str:
    """Escaped, lightly-formatted HTML for one answer. Never raises on odd input."""
    if not text:
        return ""
    text = normalize_citations(str(text))

    out = html.escape(str(text), quote=True).strip()

    # 1. math -> placeholders (so '*' and '_' inside formulas survive the markdown rules)
    maths: list = []

    def _stash_tex(tex):
        maths.append(_MATH_OPEN + _tex_to_html(tex) + _MATH_CLOSE)
        return f"{_PH_OPEN}{len(maths) - 1}{_PH_CLOSE}"

    def _stash(m):
        return _stash_tex(m.group(1) if m.group(1) is not None else m.group(2))

    out = _MATH.sub(_stash, out)
    out = _DOLLAR_BLOCK.sub(lambda m: _stash_tex(m.group(1)), out)
    out = _DOLLAR_INLINE.sub(lambda m: _stash_tex(m.group(1)) if _is_dollar_math(m.group(1)) else m.group(0), out)

    # 2. line by line: headings, lists (nested by indentation), paragraphs
    html_parts: list = []
    stack: list = []                     # [(indent, "ul" | "ol")]
    para: list = []                      # consecutive plain lines -> one paragraph

    def _close_to(indent: int):
        while stack and stack[-1][0] > indent:
            html_parts.append(f"</li></{stack.pop()[1]}>")

    def _flush_para():
        if para:
            html_parts.append('<div style="margin:0 0 8px 0;">' + "<br>".join(_inline(p) for p in para) + "</div>")
            para.clear()

    def _close_all():
        _close_to(-1)

    table: list = []                     # consecutive "| a | b |" lines -> one table

    def _flush_table():
        if table:
            html_parts.append(_table_html(table))
            table.clear()

    for raw in out.split("\n"):
        line = raw.rstrip()
        if _is_table_line(line):
            _flush_para(); _close_all()
            table.append(line)
            continue
        _flush_table()
        if not line.strip():
            _flush_para()
            _close_all()
            continue

        head = _HEADING.match(line)
        bullet = _BULLET.match(line)
        number = None if bullet else _NUMBERED.match(line)

        if head:
            _flush_para(); _close_all()
            html_parts.append(f'<div style="font-weight:700;margin:6px 0 4px 0;">{_inline(head.group(1))}</div>')
        elif bullet or number:
            _flush_para()
            m, tag = (bullet, "ul") if bullet else (number, "ol")
            indent = len(m.group(1).expandtabs(4))
            item_text = m.group(2) if bullet else m.group(3)
            # a numbered list interrupted by a blank line keeps its numbers ("2." stays "2.")
            start = f' start="{int(m.group(2))}"' if number and int(m.group(2)) != 1 else ""
            open_tag = _UL_OPEN if tag == "ul" else _OL_OPEN.format(start=start)
            if stack and indent < stack[-1][0]:
                _close_to(indent)
            if stack and indent == stack[-1][0]:
                if stack[-1][1] == tag:
                    html_parts.append("</li>")                       # sibling item
                else:
                    html_parts.append(f"</li></{stack.pop()[1]}>")   # list type changed
                    stack.append((indent, tag))
                    html_parts.append(open_tag)
            else:
                stack.append((indent, tag))                           # deeper (or first) level
                html_parts.append(open_tag)
            html_parts.append(_LI_OPEN + _inline(item_text))
        elif stack and (len(line) - len(line.lstrip())) > stack[-1][0]:
            html_parts.append("<br>" + _inline(line.strip()))         # continuation of a list item
        else:
            _close_all()
            para.append(line.strip())

    _flush_table()
    _flush_para()
    _close_all()

    result = "".join(html_parts)

    # 3. put the math back
    result = re.sub(f"{_PH_OPEN}(\\d+){_PH_CLOSE}", lambda m: maths[int(m.group(1))], result)
    return result


def trim_partial(text: str) -> str:
    """
    Text that is still being written can end mid-formula or mid-citation
    (a lone "\\(", or "[2,"). Rendering that would flicker raw symbols,
    so cut the unfinished tail; the next chunk completes it.
    """
    if not text:
        return ""
    for opener, closer in (("\\(", "\\)"), ("\\[", "\\]")):
        i = text.rfind(opener)
        if i != -1 and text.find(closer, i) == -1:
            text = text[:i]
    if text.count("$$") % 2:                           # an unfinished $$ display formula
        text = text[:text.rfind("$$")]
    text = re.sub(r"(?<![\\$\w])\$[A-Za-z\\][^\s$]*$", "", text)   # an unfinished $X^{1 formula
    text = re.sub(r"\[[\d,\s]*$", "", text)
    text = re.sub(r"【[^】\n]*$", "", text)          # an unfinished 【2† citation
    return text.rstrip("\\")


def short_name(name: str, limit: int = 22) -> str:
    """Fit a file name on one sidebar line: keep the start and the end, cut the middle."""
    name = str(name or "")
    if len(name) <= limit:
        return name
    tail = 10
    return name[: limit - tail - 1] + "…" + name[-tail:]


# ── Duplicate uploads and document scope ─────────────────────────────────────

def duplicate_notice(duplicates) -> str:
    """One plain sentence for files the backend skipped because they were already uploaded."""
    items = [d for d in (duplicates or []) if d.get("filename")]
    if not items:
        return ""
    parts = [f'"{d["filename"]}" is the same file as "{d.get("duplicate_of") or "one you uploaded"}"'
             for d in items]
    head = "Skipped, already uploaded: " if len(items) > 1 else "Skipped, "
    return head + "; ".join(parts) + ". Nothing new was added."


def scope_caption(names) -> str:
    """Line shown under an answer that was limited to chosen documents."""
    names = [str(n) for n in (names or []) if n]
    if not names:
        return ""
    return "📚 Asked about: " + ", ".join(short_name(n, 30) for n in names)


def scope_labels(docs) -> dict:
    """doc_id → label for the picker; the later copy of an identical file is marked."""
    labels, seen = {}, set()
    for d in docs:
        label = short_name(d.get("filename", ""), 34)
        key = d.get("content_hash")
        if key and key in seen:
            label += " · copy"
        elif key:
            seen.add(key)
        labels[d["doc_id"]] = label
    return labels


def confidence_note(detail) -> str:
    """Plain line saying what the confidence is based on, e.g. '5 of 6 statements backed …'."""
    if not detail or not detail.get("claims"):
        return ""
    parts = [f'{detail.get("backed", 0)} of {detail["claims"]} statements backed by your PDFs']
    chosen = detail.get("docs_chosen")
    if chosen:
        used = detail.get("docs_used", 0)
        if used == chosen:
            parts.append("used both chosen PDFs" if chosen == 2 else f"used all {chosen} chosen PDFs")
        else:
            parts.append(f"used {used} of {chosen} chosen PDFs")
    return " · ".join(parts)


def chat_label(chat: dict, limit: int = 34) -> str:
    """Sidebar label for a saved chat: its title, shortened to one line."""
    title = re.sub(r"\s+", " ", str(chat.get("title") or "Untitled chat")).strip()
    return title if len(title) <= limit else title[: limit - 1].rstrip() + "…"


def clean_project_name(name: str, limit: int = 40) -> str:
    """A typed project name made safe: letters, digits, - and _ only (spaces become -)."""
    text = re.sub(r"\s+", "-", str(name or "").strip())
    text = re.sub(r"[^A-Za-z0-9_-]", "", text).strip("-_")
    return text[:limit]


def project_label(project_id: str, info=None) -> str:
    """Dropdown label: 'default_project · 5 PDFs · 3 chats' (or '· new, empty')."""
    if not info or not (info.get("documents") or info.get("chats")):
        return f"{project_id} · new, empty"
    parts = [project_id]
    n = info.get("documents", 0)
    if n:
        parts.append(f"{n} PDF{'s' if n != 1 else ''}")
    c = info.get("chats", 0)
    if c:
        parts.append(f"{c} chat{'s' if c != 1 else ''}")
    return " · ".join(parts)


_FIGURE_REF = re.compile(r"\b(?:fig(?:ure)?s?|tables?)\.?\s*\d+", re.IGNORECASE)


def not_found_notice(detail, scope=None, question: str = "") -> str:
    """Warning shown above an answer the PDFs do not back ('' when the answer is supported)."""
    if not detail or detail.get("verdict") != "not_found":
        return ""
    text = ("Your PDFs don't seem to answer this question. Anything below is only the closest "
            "related information, so don't rely on it as the answer.")
    names = [str(n) for n in (scope or []) if n]
    if names:
        text += (f" You asked only {', '.join(short_name(n, 30) for n in names)}: tick all PDFs in "
                 f"\"Use these PDFs\" and ask again to search everything.")
    if _FIGURE_REF.search(question or ""):
        # Slides (and many PDFs) have no "Figure 3" in them; a page number always works.
        text += (" Many PDFs, and slides, do not number their figures, so ask about the page "
                 "instead, e.g. \"What does the chart on page 5 show?\"")
    return text


def unique_document_count(docs) -> int:
    """Distinct files: identical copies (same fingerprint) count once."""
    return len({d.get("content_hash") or d.get("filename") for d in docs})


# ── Contradiction scan status ────────────────────────────────────────────────

_SCAN_WHY = {
    "rate_limit_daily": "the AI service's daily request limit was reached",
    "rate_limit":       "the AI service was too busy",
    "error":            "an error occurred",
}
_SCAN_HINT = {
    "rate_limit_daily": "Limits refill gradually, so try again later today or tomorrow.",
    "rate_limit":       "Wait a minute or two, then click Re-scan.",
    "error":            "Click Re-scan to try again.",
}


def scan_notice(status: dict) -> str:
    """
    Plain-language warning for an INCOMPLETE contradiction scan ("" when it was fine).

    "Nothing found" and "could not check" must never look the same, so the tab shows this
    instead of an all-clear whenever some comparisons failed.
    """
    status = status or {}
    failed = int(status.get("checks_failed") or 0)
    if not status.get("scanned") or failed <= 0:
        return ""
    total = int(status.get("checks_total") or failed)
    reason = status.get("reason") or ""
    why = _SCAN_WHY.get(reason, "some checks could not run")
    hint = _SCAN_HINT.get(reason, "Click Re-scan to try again.")
    return (f"The last scan is incomplete: {failed} of {total} passage comparisons could not run "
            f"because {why}, so the list may be missing contradictions. "
            f"Results found earlier are kept. {hint}")


def scan_summary(status: dict) -> str:
    """One quiet line under the tab heading, e.g. "Last scan: 8 of 8 passage comparisons completed (2026-12-21 11:20 UTC)."."""
    status = status or {}
    if not status.get("scanned"):
        return ""
    total  = int(status.get("checks_total") or 0)
    done   = max(total - int(status.get("checks_failed") or 0), 0)
    when   = str(status.get("scanned_at") or "")[:16].replace("T", " ")
    suffix = f" ({when} UTC)" if when else ""
    return f"Last scan: {done} of {total} passage comparisons completed{suffix}."


# ── Page view (the cited sentence shown on the real PDF page) ────────────────

_PAGE_TAG = re.compile(r"\s*\[p\.\s*(\d+)\]\s*$")


def split_page_tag(text: str):
    """'The limit is 4,000 IU. [p. 5]' -> ('The limit is 4,000 IU.', 5); no tag -> (text, None)."""
    text = text or ""
    m = _PAGE_TAG.search(text)
    if not m:
        return text.strip(), None
    return text[:m.start()].strip(), int(m.group(1))


def page_view_caption(result: dict, asked_page=None, section: str = "") -> str:
    """One line under the page image: what is highlighted, and where."""
    page = result.get("page") or asked_page
    mode = result.get("mode")
    if mode == "region":
        what = "table" if section == "table" else "figure"
        return f"Page {page} — the {what} is outlined in orange."
    if mode == "text":
        moved = (f" (the passage continues from page {asked_page})"
                 if asked_page and page and page != asked_page else "")
        partial = "" if result.get("coverage", 0) >= 0.6 else " Only part of the quote matched the page text."
        return f"Page {page} — the quoted text is highlighted in yellow{moved}.{partial}"
    return f"Page {page}. " + (result.get("note") or "No highlight available.")


def source_kind_badge(section: str) -> str:
    """A small label for a citation that is a table or a figure (empty for normal text)."""
    return {"table": "📊 Table", "figure": "🖼 Figure"}.get(section or "", "")


# ── Quality check report ─────────────────────────────────────────────────────

EVAL_HEADLINE = [
    ("hit@6",         "Search finds the right page",           "Share of questions where the passage that answers it is among the 6 passages the AI is given."),
    ("hit@1",         "…as the very first result",             "Share of questions where that passage is ranked first."),
    ("mrr",           "Ranking quality (MRR)",                 "1 when the right passage is always first, 0.5 when always second; 0 when missed."),
    ("facts_found",   "Key facts in the evidence",             "Share of the expected key facts (numbers, names, terms) present in the passages found."),
    ("correct",       "Answers state the key facts",           "Share of the expected key facts that the answer actually states."),
    ("cited_right",   "Answers cite the right page",           "Share of answers with a citation pointing to the page the question came from."),
    ("grounded",      "Answers backed by the PDFs",            "Share of answers the confidence check found backed by the PDFs."),
    ("refused_right", "Says \"not in your PDFs\" correctly",   "For questions the PDFs cannot answer: share where the app said so instead of inventing."),
]


def pct(value) -> str:
    return "—" if value is None else f"{value:.0%}"


def eval_rows(report: dict) -> list:
    """One row per test question, in plain words, for the report table."""
    rows = []
    for r in (report or {}).get("results", []):
        refusal = r.get("type") == "not_in_docs"
        pages = ", ".join(str(p) for p in r.get("pages") or [])
        expected = "not in the PDFs" if refusal else f"{short_name(r.get('doc') or '', 28)} p. {pages}".strip()
        if refusal:
            search = "—"
        elif r.get("rank"):
            search = f"✅ #{r['rank']}"
        elif r.get("right_doc"):
            search = "⚠️ right PDF, other page"
        else:
            search = "❌ missed"
        row = {"Question": r.get("question", ""), "Expected source": expected, "Search": search,
               "Facts in evidence": "—" if refusal else pct(r.get("facts_found"))}
        if "answer_error" in r:
            row["Answer"] = f"⏸ could not run ({r['answer_error']})"
        elif "answer" in r:
            if refusal:
                row["Answer"] = "✅ said not in PDFs" if r.get("refused_right") else "❌ answered anyway"
            else:
                row["Answer"] = f"{pct(r.get('correct'))} of facts" + (" · cited ✅" if r.get("cited_right") else " · cited ❌")
        if r.get("error"):
            row["Search"] = "⚠️ error"
        rows.append(row)
    return rows
