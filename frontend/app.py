import html as _html
import time
import uuid

import streamlit as st
import streamlit.components.v1 as components

from api_client import api
from formatting import (EVAL_HEADLINE, eval_rows, pct, page_view_caption, source_kind_badge, split_page_tag, chat_label, clean_project_name, confidence_note, not_found_notice, project_label, duplicate_notice, format_answer, scan_notice,
                        scan_summary, scope_caption, scope_labels, short_name, trim_partial,
                        unique_document_count)
from chat_export import chat_markdown, chat_pdf, export_filename


@st.cache_data(show_spinner=False, max_entries=8)
def _chat_files(messages_json: str, title: str, project: str) -> tuple:
    """(Markdown text, PDF bytes) of a chat; made again only when the chat changes."""
    import json
    messages = json.loads(messages_json)
    return chat_markdown(messages, title, project), chat_pdf(messages, title, project)


@st.cache_data(ttl=8, show_spinner=False)
def _get_docs(project_id: str):
    return api.get_documents(project_id)

@st.cache_data(ttl=10, show_spinner=False)
def _is_online() -> bool:
    return api.is_online()

@st.cache_data(ttl=20, show_spinner=False)
def _get_ai_status() -> dict:
    return api.get_ai_status()

def _vision_limit_note() -> str:
    """A sidebar line when the image model (which describes charts) has used up its day."""
    vision = (_get_ai_status() or {}).get("vision") or {}
    if not vision.get("daily_limit"):
        return ""
    since = ""
    if vision.get("since"):                  # "how long ago": the containers' clock is UTC
        import time
        minutes = max(0, int((time.time() - vision["since"]) // 60))
        since = (f" (about {minutes // 60} hour{'s' if minutes >= 120 else ''} ago)" if minutes >= 60
                 else f" ({minutes} min ago)")
    return (f"⏳ The image model has used up its daily requests{since}. Charts read now get only "
            "their text; they are described properly by themselves the next night.")


@st.cache_data(ttl=60, show_spinner=False)
def _get_guide(doc_id: str) -> dict:
    return api.get_source_guide(doc_id)

# Contradictions / gaps are also produced automatically in the background after
# upload, so read them from the backend (short cache) instead of freezing the
# first — usually empty — result in session_state.
@st.cache_data(ttl=5, show_spinner=False)
def _get_contradictions(project_id: str, scope=None):
    return api.get_contradictions(project_id, list(scope) if scope else None)

@st.cache_data(ttl=5, show_spinner=False)
def _get_contra_status(project_id: str):
    return api.get_contradiction_status(project_id)

@st.cache_data(ttl=5, show_spinner=False)
def _get_gaps(project_id: str):
    return api.get_gaps(project_id)

@st.cache_data(ttl=15, show_spinner=False)
def _get_projects():
    return api.list_projects()

@st.cache_data(ttl=30, show_spinner=False)
def _get_chats(project_id: str):
    return api.list_chats(project_id)


@st.cache_data(ttl=10, show_spinner=False)
def _search_chats(project_id: str, query: str):
    return api.list_chats(project_id, query)


def _remember_chat():
    """Put the open chat in the address bar, so a refresh reopens it."""
    if st.session_state.get("messages"):
        st.query_params["chat"] = st.session_state["session_id"]
    _get_chats.clear()
    _get_projects.clear()


def _open_chat(chat: dict) -> bool:
    """Show a saved chat and continue it (same session id, so follow-ups keep their context)."""
    if not chat or not chat.get("messages"):
        return False
    if chat.get("project_id") and chat["project_id"] != st.session_state.get("project_id"):
        _reset_project_state(chat["project_id"])
    st.session_state["session_id"] = chat["session_id"]
    st.session_state["messages"] = chat["messages"]
    st.session_state["pending_input"] = ""
    st.query_params["chat"] = chat["session_id"]
    return True


def _start_new_chat():
    st.session_state["messages"] = []
    st.session_state["session_id"] = str(uuid.uuid4())
    st.query_params.pop("chat", None)


def esc(value) -> str:
    """HTML-escape any text before it is placed inside unsafe_allow_html markup."""
    return _html.escape(str(value if value is not None else ""), quote=True)


@st.cache_data(ttl=600, max_entries=40, show_spinner=False)
def _page_image(chunk_id: str, quote: str, doc_id: str, page: int) -> dict:
    return api.get_page_image(chunk_id=chunk_id, quote=quote, doc_id=doc_id, page=page)


def show_pdf_page(chunk_id: str = "", quote: str = "", doc_id: str = "", page: int = 0,
                  section: str = ""):
    """The real PDF page with the quoted sentence highlighted (or the table/figure outlined)."""
    with st.spinner("Opening the page…"):
        res = _page_image(chunk_id, quote or "", doc_id, int(page or 0))
    if res.get("error"):
        st.warning(f"Could not open the page: {res['error']}")
        return
    st.image(res["png"], width="stretch")
    st.caption(page_view_caption(res, page, section))


def _reset_project_state(project_id: str):
    """Switch project: drop everything that belongs to the previous one."""
    st.session_state["project_id"] = project_id
    st.session_state["session_id"] = str(uuid.uuid4())
    for key in ("messages", "upload_jobs", "failed_uploads", "skipped_uploads"):
        st.session_state[key] = []
    st.session_state["scope_custom"] = False
    st.session_state.pop("chat_scope", None)
    for key in ("questions_cache", "questions_topic", "insights_cache",
                "insights_topic", "timeline_events", "collection_brief", "gaps_chosen",
                "questions_scope", "insights_scope", "timeline_scope", "brief_scope"):
        st.session_state.pop(key, None)
    _get_docs.clear()
    _get_contradictions.clear()
    _get_contra_status.clear()
    _get_gaps.clear()
    _get_chats.clear()
    _get_projects.clear()
    st.query_params.pop("chat", None)

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocuMind",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ── */
.stApp { background-color: #0E1117; color: #E2E8F0; }

[data-testid="stSidebar"] {
    background-color: #13151F;
    border-right: 1px solid #1E2535;
}

/* ── Hide default Streamlit chrome ── */
footer { visibility: hidden; }

/* ── App header ── */
.app-header {
    background: linear-gradient(135deg, #6C63FF 0%, #3B82F6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.5px;
}
.app-subheader {
    color: #4A5568;
    font-size: 0.85rem;
    margin-top: -6px;
}

/* ── Status badge ── */
.badge-online  { background:#1C3A2A; color:#4ADE80; border:1px solid #22543D;
                 border-radius:20px; padding:3px 10px; font-size:11px; }
.badge-offline { background:#3A1C1C; color:#FC8181; border:1px solid #542222;
                 border-radius:20px; padding:3px 10px; font-size:11px; }

/* ── Chat bubbles ── */
.user-bubble {
    background: linear-gradient(135deg, #6C63FF, #4F46E5);
    color: white;
    border-radius: 18px 18px 4px 18px;
    padding: 12px 16px;
    margin: 6px 0 6px auto;
    max-width: 78%;
    font-size: 0.9rem;
    line-height: 1.5;
    box-shadow: 0 4px 15px #6C63FF30;
}
.assistant-bubble {
    background: #1A1F2E;
    color: #CBD5E0;
    border-radius: 18px 18px 18px 4px;
    padding: 12px 16px;
    margin: 6px auto 6px 0;
    max-width: 85%;
    font-size: 0.9rem;
    line-height: 1.6;
    border-left: 3px solid #6C63FF;
}

/* ── Citation card ── */
.citation-card {
    background: #141824;
    border: 1px solid #1E2535;
    border-left: 4px solid #00D4FF;
    border-radius: 8px;
    padding: 10px 14px;
    margin: 5px 0;
    font-size: 0.82rem;
}
.citation-title { color: #00D4FF; font-weight: 600; }
.citation-meta  { color: #4A5568; font-size: 0.75rem; margin: 2px 0; }
.citation-text  { color: #718096; font-style: italic; margin-top: 6px; }
.citation-exact-quote {
    background: #0D1F2D;
    border-left: 3px solid #00D4FF;
    color: #E2E8F0;
    font-style: italic;
    font-size: 0.84rem;
    padding: 8px 12px;
    margin: 8px 0 4px 0;
    border-radius: 0 6px 6px 0;
    line-height: 1.6;
}
.citation-full-text {
    color: #4A5568;
    font-size: 0.78rem;
    margin-top: 4px;
    line-height: 1.5;
    padding: 4px 0;
}

/* ── Confidence bar ── */
.conf-high   { color: #4ADE80; }
.conf-medium { color: #FBBF24; }
.conf-low    { color: #FC8181; }

/* ── File status dots ── */
.dot-indexed    { color: #4ADE80; }
.dot-processing { color: #FBBF24; }
.dot-failed     { color: #FC8181; }
.dot-queued     { color: #718096; }

/* ── Follow-up buttons ── */
div[data-testid="stHorizontalBlock"] .stButton > button {
    background: #141824;
    color: #7C8FAC;
    border: 1px solid #1E2D45;
    border-radius: 20px;
    font-size: 0.78rem;
    padding: 4px 12px;
    transition: all 0.2s;
}
div[data-testid="stHorizontalBlock"] .stButton > button:hover {
    border-color: #6C63FF;
    color: #A5B4FC;
    background: #16192A;
}

/* ── Section labels ── */
.section-label {
    color: #4A5568;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin: 14px 0 6px 0;
}

/* ── Project pill ── */
.project-pill {
    background: #1A1F35;
    border: 1px solid #2D3A5E;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.78rem;
    color: #818CF8;
    display: inline-block;
}

/* ── Doc row ── */
.doc-row {
    background: #141824;
    border: 1px solid #1E2535;
    border-radius: 8px;
    padding: 10px 14px;
    margin: 4px 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 40px 20px;
    color: #A0AEC0;          /* 8:1 on the dark page (was 1.6:1, nearly invisible) */
}
.empty-icon { font-size: 3rem; }

/* ── Divider ── */
.custom-divider {
    border: none;
    border-top: 1px solid #1E2535;
    margin: 12px 0;
}

/* ── Live answer status line ── */
.stream-status {
    color: #6C63FF;
    font-size: 0.75rem;
    margin: 2px 0 6px 6px;
    opacity: 0.85;
}

/* ── Chat bubble animations ── */
.user-bubble {
    width: fit-content;
    margin-left: auto !important;
    animation: fadeSlideIn 0.25s ease;
}
.assistant-bubble {
    animation: fadeSlideIn 0.25s ease;
}
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Typing indicator (3 bouncing dots) ── */
.typing-indicator {
    display: flex;
    align-items: center;
    gap: 5px;
    padding: 12px 18px;
    background: #1A1F2E;
    border-radius: 18px 18px 18px 4px;
    border-left: 3px solid #6C63FF;
    width: fit-content;
    margin: 8px 0;
}
.typing-dot {
    width: 8px; height: 8px;
    background: #6C63FF;
    border-radius: 50%;
    animation: typingBounce 1.2s infinite;
}
.typing-dot:nth-child(2) { animation-delay: 0.2s; }
.typing-dot:nth-child(3) { animation-delay: 0.4s; }
@keyframes typingBounce {
    0%, 60%, 100% { transform: translateY(0); opacity: 0.4; }
    30%            { transform: translateY(-6px); opacity: 1; }
}

/* ── Premium chat input styling ── */
[data-testid="stChatInput"] {
    border: 1px solid #2D3A5E !important;
    border-radius: 14px !important;
    background: #141824 !important;
    box-shadow: 0 0 0 2px #6C63FF22 !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #6C63FF !important;
    box-shadow: 0 0 0 3px #6C63FF33 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Session state defaults ───────────────────────────────────────────────────
def _init_state():
    defaults = {
        "project_id":    "default_project",
        "session_id":    str(uuid.uuid4()),
        "messages":      [],       # {"role": "user|assistant", "content": "...", "meta": {...}}
        "upload_jobs":   [],       # [{"filename": ..., "job_id": ..., "doc_id": ...}]
        "failed_uploads": [],      # [{"filename": ..., "error": ...}]
        "skipped_uploads": [],     # [{"filename": ..., "duplicate_of": ...}] already-uploaded files
        "scope_custom":  False,    # True once the user edits the "Ask about" picker
        "uploader_key":  0,        # bumping this resets (empties) the file uploader
        "pending_input": "",       # pre-filled from follow-up button click
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# A refresh starts a new browser session: reopen the chat named in the address bar.
if not st.session_state.get("chat_restored"):
    st.session_state["chat_restored"] = True
    _wanted = st.query_params.get("chat")
    if _wanted and not st.session_state["messages"]:
        if not _open_chat(api.get_chat(_wanted)):
            st.query_params.pop("chat", None)


# ── Chosen PDFs ("Use these PDFs" picker above the tabs) ─────────────────────
# Worked out before the sidebar, because the Collection Brief button there uses it too.
_indexed_docs = [d for d in _get_docs(st.session_state["project_id"]) if d["status"] == "indexed"]
_labels       = scope_labels(_indexed_docs)
_valid_ids    = [d["doc_id"] for d in _indexed_docs]


def _scope_doc_ids():
    """The chosen PDFs to send with a request, or None when every PDF should be used."""
    if len(_valid_ids) < 2 or not st.session_state["scope_custom"]:
        return None
    picked = [i for i in st.session_state.get("chat_scope", []) if i in _valid_ids]
    return picked if 0 < len(picked) < len(_valid_ids) else None


def _scope_key():
    """Hashable form of the current choice (None = all PDFs), to tell results apart."""
    ids = _scope_doc_ids()
    return tuple(sorted(ids)) if ids else None


def _scope_names():
    return [_labels[i].replace(" · copy", "") for i in (_scope_doc_ids() or []) if i in _labels]


def _remember_ai_error(feature: str) -> bool:
    """After an AI feature call: keep its failure reason to show after the rerun. True = it failed."""
    st.session_state[f"ai_error_{feature}"] = api.last_error
    return bool(api.last_error)


def _show_ai_error(feature: str):
    """Show (once) why the last run of this feature produced nothing, e.g. the AI's daily limit."""
    msg = st.session_state.pop(f"ai_error_{feature}", "")
    if msg:
        st.warning(f"**The AI could not run.** {msg}", icon="⚠️")


def _scope_banner(what: str):
    """One line on a tab saying it is limited to the chosen PDFs."""
    names = _scope_names()
    if names:
        st.caption(f"📚 {what}: {', '.join(names)}")


def _stale_note(stored_key):
    """Results made for a different choice of PDFs must say so."""
    if stored_key != _scope_key():
        st.caption("⚠️ These results were made for a different choice of PDFs. Run again to update them.")


# ── Sidebar ──────────────────────────────────────────────────────────────────
@st.fragment(run_every=2)
def _upload_progress():
    """Sidebar progress bars. Polls every 2 s; when a job ends, refreshes the whole page once."""
    st.markdown('<div class="section-label">⏳ Processing</div>', unsafe_allow_html=True)
    still_running = []
    finished      = False

    for job in st.session_state["upload_jobs"]:
        status = api.get_job_status(job["job_id"])
        pct    = status.get("progress", 0)
        stage  = status.get("status", "queued")

        if stage == "completed":
            finished = True
            _get_docs.clear()
            st.toast(f"✓ {job['filename']} is indexed", icon="✅")
        elif stage == "failed":
            finished = True
            st.session_state["failed_uploads"].append({
                "filename": job["filename"],
                "error":    status.get("error", "processing failed"),
            })
        else:
            st.markdown(
                f'<span class="dot-processing">⟳</span> {esc(job["filename"])}',
                unsafe_allow_html=True,
            )
            st.progress(pct / 100, text=f"{pct}% — {status.get('stage','…')}")
            still_running.append(job)

    st.session_state["upload_jobs"] = still_running
    if finished:
        # new documents / errors live outside this fragment, so redraw the page once
        st.rerun()


@st.fragment(run_every=5)
def _visuals_watch(project_id: str, reading: tuple):
    """Every 5 s: has any of these tables & charts readings finished? Then redraw the page once."""
    try:
        docs = api.get_documents(project_id)
    except Exception:
        return
    still = tuple(sorted(d["doc_id"] for d in docs if d.get("visuals") == "running"))
    if still != reading:
        _get_docs.clear()
        st.rerun()


with st.sidebar:
    # Logo + status — single row, no columns to avoid wrapping
    online = _is_online()
    badge  = "badge-online" if online else "badge-offline"
    label  = "● Online" if online else "● Offline"
    st.markdown(
        f'<div style="display:flex;align-items:center;justify-content:space-between;'
        f'padding:4px 0 2px 0;">'
        f'  <div class="app-header" style="font-size:1.5rem;">🧠 DocuMind</div>'
        f'  <span class="{badge}" style="white-space:nowrap;">{label}</span>'
        f'</div>'
        f'<div class="app-subheader">Multi-PDF Intelligence</div>',
        unsafe_allow_html=True,
    )
    if not online:
        if st.button("🔄 Reconnect", key="reconnect_btn", use_container_width=True):
            st.rerun()
    else:
        _ai = _get_ai_status()
        if _ai.get("backup_active"):
            _why = {"daily limit": "used up its daily requests",
                    "busy": "is busy",
                    "unreachable": "cannot be reached",
                    "model not found": "is no longer available"}.get(_ai.get("reason"), "is unavailable")
            if _ai.get("other_provider_active"):
                st.caption(f"⚠️ GROQ's AI models cannot answer right now, so another AI provider "
                           f"answers: {_ai.get('answering_model')}. Answers still work.")
            else:
                st.caption(f"⚠️ Using the backup AI model: the main one {_why}. "
                           "Answers still work, but may be a little less detailed.")

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    # ── Project selector ─────────────────────────────────────────────────────
    st.markdown('<div class="section-label">📁 Project</div>', unsafe_allow_html=True)

    # Every project that holds PDFs or chats; the open one is listed even while empty.
    _projects = _get_projects()
    _info = {p["project_id"]: p for p in _projects}
    _ids = [p["project_id"] for p in _projects]
    if st.session_state["project_id"] not in _ids:
        _ids.insert(0, st.session_state["project_id"])
    st.session_state["project_select"] = st.session_state["project_id"]   # keep the widget in step

    def _pick_project():
        picked = st.session_state.get("project_select")
        if picked and picked != st.session_state["project_id"]:
            _reset_project_state(picked)

    def _create_named_project():
        raw = st.session_state.get("new_project_name", "")
        name = clean_project_name(raw)
        st.session_state["new_project_name"] = ""
        st.session_state["project_name_error"] = bool(raw.strip()) and not name
        if name and name != st.session_state["project_id"]:
            _reset_project_state(name)

    st.selectbox(
        "Project",
        options=_ids,
        key="project_select",
        format_func=lambda pid: project_label(pid, _info.get(pid)),
        on_change=_pick_project,
        label_visibility="collapsed",
        help="Switch project. A new project appears here once it has a PDF or a chat.",
    )

    col_proj, col_new = st.columns([3, 1])
    with col_proj:
        st.text_input(
            "New project",
            key="new_project_name",
            placeholder="New project name…",
            label_visibility="collapsed",
            on_change=_create_named_project,
            help="Type a name and press Enter to start a new project (or open one by its name).",
        )
    with col_new:
        if st.button("＋", help="New project with a random name"):
            _reset_project_state(f"project-{str(uuid.uuid4())[:6]}")
            st.rerun()
    if st.session_state.pop("project_name_error", False):
        st.caption("Use letters, numbers, - or _ in a project name.")

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    # ── PDF Upload ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">📤 Upload documents</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop PDFs, Word, PowerPoint, Excel, CSV or text files here",
        type=["pdf", "docx", "pptx", "xlsx", "csv", "txt", "md"],
        help="PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), CSV and text (.txt, .md). They "
             "are turned into a PDF: one page per slide, each spreadsheet sheet as a table, so page "
             "and slide questions work the same. Old .doc / .ppt / .xls files: save them as "
             ".docx / .pptx / .xlsx first.",
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"uploader_{st.session_state['uploader_key']}",
    )

    if uploaded and st.button("⬆ Upload & Index", use_container_width=True):
        with st.spinner("Sending to backend…"):
            result = api.upload_pdfs(uploaded, st.session_state["project_id"])

        if result.get("error"):
            st.error(f"Upload failed: {result['error']}")
        for item in result.get("accepted", []):
            st.session_state["upload_jobs"].append(item)

        for dup in result.get("duplicates", []):
            st.session_state["skipped_uploads"].append(dup)

        _why = result.get("rejected_why") or {}
        for name in result.get("rejected", []):
            # kept in session state so the message survives the uploader reset below
            st.session_state["failed_uploads"].append(
                {"filename": name, "error": f"rejected: {_why.get(name, 'not a supported file')}"}
            )

        # Empty the uploader once files were accepted, so a second click can't
        # queue the same PDFs again (that used to block the worker for minutes).
        if result.get("accepted") or result.get("duplicates"):
            _get_docs.clear()
            _get_projects.clear()
            st.session_state["uploader_key"] += 1
            st.rerun()

    # ── Upload Progress ──────────────────────────────────────────────────────
    # A fragment re-runs on its own timer, so polling never restarts (or blocks)
    # the rest of the page: tabs, chat and buttons stay usable while indexing.
    if st.session_state["upload_jobs"]:
        _upload_progress()

    # A tables & charts reading runs for minutes after the upload is done: watch it, so the
    # document list updates by itself when it finishes (it used to say "Reading…" until a click).
    _reading = sorted(d["doc_id"] for d in _get_docs(st.session_state["project_id"])
                      if d.get("visuals") == "running")
    if _reading:
        _visuals_watch(st.session_state["project_id"], tuple(_reading))

    if st.session_state["failed_uploads"]:
        for f in st.session_state["failed_uploads"]:
            st.error(f"✗ {f['filename']}: {f['error']}")
        if st.button("Dismiss errors", key="dismiss_failed"):
            st.session_state["failed_uploads"] = []
            st.rerun()

    if st.session_state["skipped_uploads"]:
        st.info(duplicate_notice(st.session_state["skipped_uploads"]))
        if st.button("Dismiss", key="dismiss_skipped"):
            st.session_state["skipped_uploads"] = []
            st.rerun()

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    # ── Indexed Documents ────────────────────────────────────────────────────
    st.markdown('<div class="section-label">📄 Indexed Documents</div>', unsafe_allow_html=True)

    docs = _get_docs(st.session_state["project_id"])

    if not docs:
        st.markdown(
            '<p style="color:#A0AEC0;font-size:0.8rem;">No documents yet. Upload PDFs, Word, PowerPoint, Excel or text files above.</p>',
            unsafe_allow_html=True,
        )
    else:
        for doc in docs:
            status_map = {
                "indexed":    ("dot-indexed",    "✓"),
                "processing": ("dot-processing", "⟳"),
                "failed":     ("dot-failed",     "✗"),
                "queued":     ("dot-queued",     "◌"),
            }
            css, icon = status_map.get(doc["status"], ("dot-queued", "◌"))
            pages = f'{doc["page_count"]}pg' if doc["page_count"] else ""
            if doc["status"] == "indexed":
                with st.expander(f'{icon} {short_name(doc["filename"])}  {pages}'):
                    # the full name (the label above is shortened to fit)
                    st.markdown(
                        f'<div style="color:#A0AEC0;font-size:0.78rem;word-break:break-all;'
                        f'margin-bottom:6px;">{esc(doc["filename"])}</div>',
                        unsafe_allow_html=True,
                    )
                    if doc.get("duplicate_of"):
                        st.caption(f"Same file as \"{doc['duplicate_of']}\". You can delete this copy.")
                    guide = _get_guide(doc["doc_id"])
                    if guide.get("summary"):
                        st.markdown(
                            f'<div style="color:#A0AEC0;font-size:0.82rem;margin-bottom:6px;">'
                            f'{esc(guide["summary"])}</div>',
                            unsafe_allow_html=True,
                        )
                    if guide.get("key_topics"):
                        tags = " ".join(
                            f'<span style="background:#1A2535;color:#00D4FF;'
                            f'border-radius:4px;padding:2px 7px;font-size:0.72rem;">{esc(t)}</span>'
                            for t in guide["key_topics"]
                        )
                        st.markdown(tags, unsafe_allow_html=True)
                    # Tables & charts: read automatically for new uploads; older ones on request
                    _vision_note = _vision_limit_note()
                    if doc.get("visuals") == "done":
                        _weak = int(doc.get("visuals_weak") or 0)
                        if not _weak:
                            st.caption("📊 Tables and charts are read too.")
                        else:
                            st.caption(f"📊 Tables and charts are read too, but {_weak} chart(s) have only "
                                       "their text read (the image model was busy). They are described "
                                       "properly by themselves every night; the button does it now.")
                            if _vision_note:
                                st.caption(_vision_note)
                            if st.button("✨ Describe them properly", key=f"vis_improve_{doc['doc_id']}",
                                         help="Reads only those charts again. Good descriptions are kept, and "
                                              "a chart is changed only if the image model now describes it, "
                                              "so nothing gets worse."):
                                res = api.read_visuals(doc["doc_id"], redo=True)
                                if res.get("error"):
                                    st.error(f"Could not start: {res['error']}")
                                else:
                                    _get_docs.clear()
                                    st.rerun()
                    elif doc.get("visuals") == "running":
                        st.caption("📊 Reading tables and charts… a few minutes (the image model "
                                   "reads only a few pictures a minute). The text is searchable already, "
                                   "and this updates by itself when it is done.")
                        if _vision_note:
                            st.caption(_vision_note)
                        # Only when it has run far longer than normal (e.g. the worker restarted):
                        # shown during a normal reading, it looked like an error.
                        if doc.get("visuals_stuck") and st.button(
                                "↻ Try again", key=f"vis_redo_{doc['doc_id']}",
                                help="This reading has taken much longer than normal, so it probably "
                                     "stopped (e.g. after a restart). Starts it again; nothing is lost."):
                            res = api.read_visuals(doc["doc_id"], redo=True)
                            if res.get("error"):
                                st.error(f"Could not start: {res['error']}")
                            else:
                                _get_docs.clear()
                                st.rerun()
                    elif st.button("📊 Read tables & charts", key=f"vis_{doc['doc_id']}",
                                   help="Uploaded before this feature: read its tables and describe its "
                                        "charts and diagrams so questions about them can be answered."):
                        res = api.read_visuals(doc["doc_id"])
                        if res.get("error"):
                            st.error(f"Could not start: {res['error']}")
                        else:
                            _get_docs.clear()
                            st.rerun()
                    if st.button("🗑 Delete", key=f"del_{doc['doc_id']}"):
                        with st.spinner("Deleting and rebuilding index…"):
                            res = api.delete_document(doc["doc_id"])
                        if res.get("status") == "error":
                            st.error(f"Delete failed: {res.get('error')}")
                        else:
                            _get_docs.clear()
                            st.rerun()
            else:
                col_info, col_del = st.columns([5, 1])
                with col_info:
                    st.markdown(
                        f'<span class="{css}">{icon}</span> '
                        f'<span style="font-size:0.82rem;color:#A0AEC0">{esc(short_name(doc["filename"], 24))}</span>'
                        f'<span style="color:#718096;font-size:0.72rem;"> {pages}</span>',
                        unsafe_allow_html=True,
                    )
                with col_del:
                    if st.button("🗑", key=f"del_{doc['doc_id']}", help="Delete"):
                        res = api.delete_document(doc["doc_id"])
                        if res.get("status") == "error":
                            st.error(f"Delete failed: {res.get('error')}")
                        else:
                            _get_docs.clear()
                            st.rerun()

    # ── Collection Brief ─────────────────────────────────────────────────────
    indexed_count = len([d for d in docs if d["status"] == "indexed"]) if docs else 0
    if indexed_count > 0:
        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
        if st.button("📋 Generate Collection Brief", use_container_width=True):
            with st.spinner("Generating briefing…"):
                brief_data = api.generate_brief(st.session_state["project_id"], _scope_doc_ids())
            if brief_data.get("error"):
                st.warning(f"**The AI could not run.** {brief_data['error']}", icon="⚠️")
            else:
                st.session_state["collection_brief"] = brief_data.get("brief", "")
                st.session_state["brief_scope"] = _scope_key()
        if st.session_state.get("collection_brief"):
            if st.session_state.get("brief_scope") != _scope_key():
                st.caption("⚠️ Made for a different choice of PDFs. Generate again to update.")
            elif _scope_key():
                st.caption("📚 Brief of the chosen PDFs only.")
            st.markdown(
                f'<div style="background:#0D1A0D;border:1px solid #2D4A2D;border-left:4px solid #4ADE80;'
                f'border-radius:8px;padding:12px 16px;margin-top:8px;">'
                f'<div style="color:#4ADE80;font-weight:700;font-size:0.78rem;margin-bottom:6px;">📋 COLLECTION BRIEF</div>'
                f'<div style="color:#A0AEC0;font-size:0.83rem;line-height:1.6;">'
                f'{esc(st.session_state["collection_brief"])}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    # ── New chat button ──────────────────────────────────────────────────────
    if st.button("💬 New Chat", use_container_width=True):
        _start_new_chat()
        st.rerun()

    # ── Past chats ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">🕘 Past chats</div>', unsafe_allow_html=True)
    _all_chats = _get_chats(st.session_state["project_id"])
    _chat_query = ""
    if _all_chats:
        _chat_query = st.text_input("Search past chats", key="chat_search", label_visibility="collapsed",
                                    placeholder="🔍 Search past chats",
                                    help="Finds the chats that contain every word you type, in a "
                                         "question or an answer.").strip()
    _chats = _search_chats(st.session_state["project_id"], _chat_query) if _chat_query else _all_chats
    if not _all_chats:
        st.caption("No saved chats yet. Your questions are saved here automatically.")
    elif _chat_query and not _chats:
        st.caption(f"No chat contains \"{_chat_query}\".")
    elif _chat_query:
        st.caption(f"{len(_chats)} chat{'s' if len(_chats) != 1 else ''} found")
    for _chat in _chats[:20]:
        _sid = _chat["session_id"]
        _current = _sid == st.session_state["session_id"]
        _n = _chat.get("questions", 0)
        col_open, col_del = st.columns([4, 1])
        with col_open:
            if st.button(
                ("▸ " if _current else "") + chat_label(_chat),
                key=f"chat_{_sid}",
                use_container_width=True,
                disabled=_current,
                help=f'{_chat.get("title", "")}\n\n{_n} question{"s" if _n != 1 else ""}',
            ):
                if not _open_chat(api.get_chat(_sid)):
                    st.error("That chat could not be opened.")
                    _get_chats.clear()
                st.rerun()
            if _chat.get("match"):                       # searching: where the words are
                st.caption(_chat["match"])
        with col_del:
            if st.button("", icon=":material/delete:", key=f"delchat_{_sid}",
                         help="Delete this chat", use_container_width=True):
                api.delete_chat(_sid)
                if _current:
                    _start_new_chat()
                _get_chats.clear()
                _search_chats.clear()
                st.rerun()


# ── Main area ────────────────────────────────────────────────────────────────

def _scope_edited():
    st.session_state["scope_custom"] = True


if len(_valid_ids) >= 2:
    if st.session_state["scope_custom"]:
        st.session_state["chat_scope"] = [
            i for i in st.session_state.get("chat_scope", []) if i in _valid_ids
        ]
    else:
        st.session_state["chat_scope"] = list(_valid_ids)
    st.multiselect(
        "Use these PDFs",
        options=_valid_ids,
        format_func=lambda i: _labels.get(i, i),
        key="chat_scope",
        on_change=_scope_edited,
        help="Chat, Contradictions, Knowledge Gaps, Smart Questions, Insights, Timeline and the "
             "Collection Brief use only the ticked PDFs. All are used by default.",
    )
    if not st.session_state["chat_scope"]:
        st.caption("Nothing picked, so every PDF will be used.")

# The Quality tab is a developer tool, not for everyday users: it is shown only when the
# address has ?dev=1 (e.g. http://localhost:8501/?dev=1). It stays on for the session.
if st.query_params.get("dev") == "1":
    st.session_state["dev_mode"] = True
_DEV_MODE = bool(st.session_state.get("dev_mode"))

_tabs = st.tabs([
    "💬  Chat",
    "📄  Documents",
    "⚡  Contradictions",
    "🔍  Knowledge Gaps",
    "💡  Smart Questions",
    "🔮  Insights",
    "📅  Timeline",
] + (["📏  Quality"] if _DEV_MODE else []))
tab_chat, tab_docs, tab_contra, tab_gaps, tab_questions, tab_insights, tab_timeline = _tabs[:7]
tab_quality = _tabs[7] if _DEV_MODE else None


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — CHAT  (ChatGPT-style)
# ════════════════════════════════════════════════════════════════════════════

with tab_chat:

    # ── pre-fill from follow-up button click ─────────────────────────────────
    prefill = st.session_state.pop("pending_input", "")

    # ════════════════════════════════════════════════════════════════════════
    # MESSAGE AREA — scrollable container (messages grow upward from bottom)
    # ════════════════════════════════════════════════════════════════════════
    chat_box = None
    if not st.session_state["messages"]:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🧠</div>
            <h3 style="color:#E2E8F0;margin:12px 0 6px">DocuMind is ready</h3>
            <p style="color:#A0AEC0;font-size:0.85rem">
                Upload PDFs in the sidebar, then ask anything.<br>
                Answers include exact page citations.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── Download this chat (questions, answers, confidence and sources) ──
        import json as _json
        _msgs = st.session_state["messages"]
        _title = next((m.get("content", "") for m in _msgs if m.get("role") == "user"), "") or "Chat"
        _title = _title if len(_title) <= 80 else _title[:77] + "…"
        try:
            _md, _pdf = _chat_files(_json.dumps(_msgs, default=str), _title, st.session_state["project_id"])
        except Exception:
            _md, _pdf = "", b""
        _sp, _c_md, _c_pdf = st.columns([6, 1.2, 1.2])
        with _c_md:
            if _md:
                st.download_button("⬇ Markdown", _md, file_name=export_filename(_title, "md"),
                                   mime="text/markdown", key="dl_chat_md", on_click="ignore",
                                   use_container_width=True,
                                   help="Download this chat as a Markdown file: every question with its "
                                        "answer, confidence and sources.")
        with _c_pdf:
            if _pdf:
                st.download_button("⬇ PDF", _pdf, file_name=export_filename(_title, "pdf"),
                                   mime="application/pdf", key="dl_chat_pdf", on_click="ignore",
                                   use_container_width=True,
                                   help="Download this chat as a PDF to send to someone.")
        # short enough that the picker, the messages and the input box fit on one screen
        chat_box = st.container(height=470, border=False)
        with chat_box:
            for idx, msg in enumerate(st.session_state["messages"]):

                # ── User bubble (right-aligned purple) ───────────────────────
                if msg["role"] == "user":
                    st.markdown(
                        f'<div class="user-bubble">{esc(msg["content"])}</div>',
                        unsafe_allow_html=True,
                    )

                # ── Assistant reply ───────────────────────────────────────────
                else:
                    clean_text = format_answer(msg["content"])
                    _asked = (st.session_state["messages"][idx - 1].get("content", "")
                              if idx > 0 and st.session_state["messages"][idx - 1]["role"] == "user" else "")
                    _missing = not_found_notice((msg.get("meta") or {}).get("confidence_detail"),
                                                msg.get("scope"), _asked)
                    if _missing:
                        st.markdown(
                            f'<div style="background:#1A1000;border:1px solid #7C4A00;'
                            f'border-left:4px solid #FBBF24;border-radius:8px;padding:10px 14px;'
                            f'margin:6px 0;max-width:85%;">'
                            f'<div style="color:#FBBF24;font-weight:700;margin-bottom:3px;">'
                            f'🔎 I couldn\'t find this in your documents</div>'
                            f'<div style="color:#A0AEC0;font-size:0.84rem;">{esc(_missing)}</div></div>',
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        f'<div class="assistant-bubble">{clean_text}</div>',
                        unsafe_allow_html=True,
                    )

                    if msg.get("scope"):
                        st.caption(scope_caption(msg["scope"]))

                    meta      = msg.get("meta", {})
                    citations = meta.get("citations", [])
                    confidence = meta.get("confidence", 0)
                    follow_ups = meta.get("follow_up_questions", [])

                    # ── Confidence bar ────────────────────────────────────────
                    if confidence:
                        conf_pct = int(confidence * 100)
                        conf_css = (
                            "conf-high"   if conf_pct >= 75 else
                            "conf-medium" if conf_pct >= 50 else
                            "conf-low"
                        )
                        col_conf, col_bar = st.columns([1, 4])
                        with col_conf:
                            st.markdown(
                                f'<span class="{conf_css}" style="font-size:0.8rem;font-weight:700">'
                                f'{conf_pct}% confidence</span>',
                                unsafe_allow_html=True,
                            )
                        with col_bar:
                            st.progress(confidence)
                        _note = confidence_note(meta.get("confidence_detail"))
                        if _note:
                            st.caption(f"{_note}. Confidence = how well your PDFs back this answer.")

                    # ── Saved answer: the same question was answered before ───
                    if meta.get("cached"):
                        _c_note, _c_btn = st.columns([4, 1])
                        with _c_note:
                            st.caption("⚡ Instant answer: this question was answered before from the same "
                                       "documents, so the saved answer was used (no AI request).")
                        with _c_btn:
                            if idx == len(st.session_state["messages"]) - 1 and st.button(
                                    "↻ Fresh answer", key=f"fresh_{idx}",
                                    help="Ask the AI again instead of using the saved answer. "
                                         "The new answer replaces the saved one."):
                                st.session_state["pending_input"] = _asked
                                st.session_state["pending_fresh"] = True
                                st.rerun()

                    # ── Citations — CLICK TO EXPAND (like a box) ──────────────
                    if citations:
                        with st.expander(
                            f"📎 {len(citations)} Source{'s' if len(citations) > 1 else ''}  ·  click to view",
                            expanded=False,
                        ):
                            for c in citations:
                                exact_quote  = c.get("exact_quote", "")
                                text_snippet = c.get("text_snippet", "")
                                display_quote = exact_quote or text_snippet
                                quote_block = (
                                    f'<div style="border-left:3px solid #00D4FF;'
                                    f'background:#0D1A25;color:#A0AEC0;font-style:italic;'
                                    f'font-size:0.82rem;padding:8px 12px;margin-top:8px;'
                                    f'border-radius:0 6px 6px 0;line-height:1.6;">'
                                    f'"{esc(display_quote)}"</div>'
                                ) if display_quote else ""
                                st.markdown(f"""
                                <div style="background:#141824;border:1px solid #1E2535;
                                    border-left:4px solid #00D4FF;border-radius:8px;
                                    padding:10px 14px;margin:5px 0;">
                                    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
                                        <span style="background:#00D4FF18;color:#00D4FF;font-weight:700;
                                            font-size:0.78rem;border-radius:4px;padding:2px 8px;">[{esc(c['number'])}]</span>
                                        <span style="color:#E2E8F0;font-weight:600;font-size:0.88rem;">
                                            📄 {esc(c['filename'])}</span>
                                        {('<span style="background:#2A2010;color:#FBBF24;font-size:0.72rem;border-radius:4px;padding:2px 6px;">' + source_kind_badge(c.get('section')) + '</span>') if source_kind_badge(c.get('section')) else ''}
                                        <span style="background:#1A2535;color:#6C63FF;font-weight:700;
                                            font-size:0.82rem;border-radius:4px;padding:2px 8px;margin-left:auto;">
                                            Page {esc(c['page_number'])}</span>
                                    </div>
                                    {quote_block}
                                </div>
                                """, unsafe_allow_html=True)
                                if c.get("chunk_id") and st.toggle(
                                    "🔍 Show it on the PDF page",
                                    key=f"pdfview_{idx}_{c['number']}",
                                ):
                                    show_pdf_page(chunk_id=c["chunk_id"], quote=display_quote,
                                                  page=c.get("page_number") or 0,
                                                  section=c.get("section", ""))

                    # ── Follow-up suggestion buttons ──────────────────────────
                    if follow_ups:
                        st.markdown(
                            '<div style="color:#718096;font-size:0.73rem;margin:8px 0 4px 0;">'
                            '💡 Follow-up suggestions</div>',
                            unsafe_allow_html=True,
                        )
                        cols = st.columns(len(follow_ups))
                        for i, (col, q) in enumerate(zip(cols, follow_ups)):
                            with col:
                                if st.button(f"↗ {q}", key=f"fu_{idx}_{i}"):
                                    st.session_state["pending_input"] = q
                                    st.rerun()

                    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

            # marker: the auto-scroll below finds the chat box through it
            st.markdown('<div class="chat-end-marker"></div>', unsafe_allow_html=True)

        # ── Auto-scroll the chat container (never the page) to the bottom ─────
        # Only when the conversation changed: opening a source's PDF page (or any other
        # click inside an older answer) must not throw the reader to the bottom.
        _n_msgs = (st.session_state.get("session_id"), len(st.session_state["messages"]))
        _scroll_now = st.session_state.get("_scrolled_for") != _n_msgs
        st.session_state["_scrolled_for"] = _n_msgs
        if _scroll_now:
            components.html("""
        <script>
        (function() {
            function scrollChat() {
                try {
                    var doc = window.parent.document;
                    var win = window.parent;
                    var marker = doc.querySelector('.chat-end-marker');
                    if (!marker) return;
                    // Walk up from the last message to the nearest scrollable box: that is the
                    // chat box. Stop at the page itself, so the page (tabs, "Ask about" picker)
                    // never scrolls away.
                    var el = marker.parentElement;
                    while (el && el !== doc.body) {
                        var tid = el.getAttribute && el.getAttribute('data-testid');
                        if (tid === 'stMain' || tid === 'stAppViewContainer' || tid === 'stTabs'
                            || el.tagName === 'SECTION' || el.tagName === 'MAIN') return;
                        var oy = win.getComputedStyle(el).overflowY;
                        if ((oy === 'auto' || oy === 'scroll') && el.scrollHeight > el.clientHeight + 5) {
                            el.scrollTop = el.scrollHeight;
                            return;
                        }
                        el = el.parentElement;
                    }
                } catch(e) {}
            }
            scrollChat();
            setTimeout(scrollChat, 120);
            setTimeout(scrollChat, 350);
            setTimeout(scrollChat, 700);
            setTimeout(scrollChat, 1200);
        })();
        </script>
            """, height=0, scrolling=False)

    # ════════════════════════════════════════════════════════════════════════
    # CHAT INPUT — placed AFTER the message container so Streamlit pins it
    #              to the BOTTOM of the page (ChatGPT behaviour)
    # ════════════════════════════════════════════════════════════════════════
    user_input = st.chat_input("Ask anything about your documents…")
    question   = user_input or prefill
    # "↻ Fresh answer" re-asks the question without the saved answer
    fresh      = bool(st.session_state.pop("pending_fresh", False)) and not user_input

    # ── Handle new question: save + fetch answer + rerun ─────────────────────
    if question:
        # 1. Store user message immediately
        st.session_state["messages"].append({"role": "user", "content": question})

        # 2. Live area: the question, then the answer growing word by word.
        #    (Inside the chat box when it exists, so the answer appears in place.)
        live_parent = chat_box if chat_box is not None else st.container()
        with live_parent:
            st.markdown(
                f'<div class="user-bubble">{esc(question)}</div>',
                unsafe_allow_html=True,
            )
            live_slot = st.empty()

        dots = (
            '<div class="typing-indicator">'
            '<div class="typing-dot"></div>'
            '<div class="typing-dot"></div>'
            '<div class="typing-dot"></div>'
            '</div>'
        )
        stage_text = {
            "searching": "Searching your documents…",
            "reasoning": "Reading the evidence…",
            "sources":   "Adding sources…",
        }

        def _paint(text: str, stage: str):
            note = f'<div class="stream-status">{stage_text.get(stage, "")}</div>' if stage else ""
            if text:
                live_slot.markdown(
                    f'<div class="assistant-bubble">{format_answer(trim_partial(text))}</div>{note}',
                    unsafe_allow_html=True,
                )
            else:
                live_slot.markdown(dots + note, unsafe_allow_html=True)

        # 3. Query backend and paint tokens as they arrive
        full_answer = ""
        metadata    = {}
        stage       = "searching"
        _paint("", stage)
        _chat_doc_ids = _scope_doc_ids()
        try:
            response = api.query_stream(
                question,
                st.session_state["project_id"],
                st.session_state["session_id"],
                doc_ids=_chat_doc_ids,
                fresh=fresh,
            )
            last_paint = 0.0
            for event in api.iter_stream(response):
                kind = event.get("type")
                if kind == "status":
                    stage = event.get("stage", stage)
                    _paint(full_answer, stage)
                elif kind == "token":
                    if event.get("replace"):
                        full_answer = ""
                    full_answer += event.get("content", "")
                    # repaint at most ~12x/second so long answers stay smooth
                    if time.time() - last_paint > 0.08:
                        _paint(full_answer, stage if stage == "reasoning" else "")
                        last_paint = time.time()
                elif kind == "metadata":
                    metadata = event
        except Exception as e:
            if full_answer:
                full_answer += f"\n\n⚠️ The connection dropped before the answer finished. `{e}`"
            else:
                full_answer = f"⚠️ Backend unreachable. Make sure FastAPI is running.\n\n`{e}`"

        # 4. Save the reply, then rerun so it renders with sources and confidence
        live_slot.empty()
        st.session_state["messages"].append({
            "role":    "assistant",
            "content": full_answer,
            "meta":    metadata,
            "scope":   [_labels[i].replace(" · copy", "") for i in (_chat_doc_ids or []) if i in _labels],
        })
        _remember_chat()
        st.rerun()



# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — DOCUMENTS
# ════════════════════════════════════════════════════════════════════════════

with tab_docs:
    st.markdown("### 📄 Documents in this project")

    docs = _get_docs(st.session_state["project_id"])

    if not docs:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">📂</div>
            <p style="color:#A0AEC0;">No documents indexed yet.<br>Upload PDFs from the sidebar.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Summary metrics
        total_pages  = sum(d.get("page_count", 0) for d in docs)
        indexed_docs = sum(1 for d in docs if d["status"] == "indexed")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total PDFs",    len(docs))
        c2.metric("Indexed",       indexed_docs)
        c3.metric("Total Pages",   total_pages)

        st.markdown("<br>", unsafe_allow_html=True)

        # Document table
        for doc in docs:
            status_map = {
                "indexed":    ("🟢", "Indexed"),
                "processing": ("🟡", "Processing"),
                "failed":     ("🔴", "Failed"),
                "queued":     ("⚪", "Queued"),
            }
            icon, label = status_map.get(doc["status"], ("⚪", doc["status"]))

            col_icon, col_name, col_pages, col_status, col_date, col_del = st.columns([1, 4, 2, 2, 3, 1])

            with col_icon:
                st.markdown(icon)
            with col_name:
                st.text(doc["filename"])
            with col_pages:
                st.markdown(f"`{doc['page_count']} pages`")
            with col_status:
                st.markdown(label)
            with col_date:
                upload_date = doc.get("upload_date", "")[:10] if doc.get("upload_date") else "—"
                st.markdown(f"_{upload_date}_")
            with col_del:
                if st.button("🗑", key=f"tab_del_{doc['doc_id']}"):
                    res = api.delete_document(doc["doc_id"])
                    if res.get("status") == "error":
                        st.error(f"Delete failed: {res.get('error')}")
                    else:
                        _get_docs.clear()
                        st.rerun()

            st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — CONTRADICTION DETECTOR
# ════════════════════════════════════════════════════════════════════════════
with tab_contra:
    st.markdown("### ⚡ Contradiction Detector")
    st.markdown(
        '<p style="color:#4A5568;font-size:0.85rem;">'
        "Finds claims in different documents that directly contradict each other. "
        "Run the scan after uploading new PDFs."
        "</p>",
        unsafe_allow_html=True,
    )

    # Check unique filenames — same file uploaded twice doesn't count
    _all_docs  = _get_docs(st.session_state["project_id"])
    _indexed   = [d for d in _all_docs if d["status"] == "indexed"]
    _unique_names = set(d["filename"] for d in _indexed)
    _unique_count = unique_document_count(_indexed)

    if _unique_count < 2:
        st.markdown(
            f'<div style="background:#1A1000;border:1px solid #7C4A00;border-left:4px solid #FBBF24;'
            f'border-radius:8px;padding:14px 18px;margin:10px 0;">'
            f'<div style="color:#FBBF24;font-weight:700;margin-bottom:4px;">⚠️ Need at least 2 different PDFs</div>'
            f'<div style="color:#A0AEC0;font-size:0.85rem;">'
            f'You currently have <b style="color:#FBBF24">{_unique_count}</b> unique document(s): '
            f'{esc(", ".join(_unique_names)) or "none"}.<br>'
            f'Upload and index <b>at least 2 different PDFs</b> to compare them for contradictions.'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    else:
        # Results are written to the DB automatically after indexing — always read them fresh
        if st.button("🔄 Re-scan Contradictions", key="run_contra"):
            with st.spinner("Re-scanning for contradictions… (usually under a minute; up to 2 if the AI service is busy)"):
                api.run_contradictions(st.session_state["project_id"])
            _get_contradictions.clear()
            _get_contra_status.clear()
            st.rerun()

    _scope_banner("Only contradictions between the chosen PDFs")
    contradictions = (
        _get_contradictions(st.session_state["project_id"], _scope_key())
        if _unique_count >= 2 else []
    )
    contra_status = (
        _get_contra_status(st.session_state["project_id"])
        if _unique_count >= 2 else {}
    )

    # A scan that could not finish must never look like "nothing found"
    _notice = scan_notice(contra_status)
    if _notice:
        st.markdown(
            f'<div style="background:#1A1000;border:1px solid #7C4A00;border-left:4px solid #FBBF24;'
            f'border-radius:8px;padding:12px 16px;margin:10px 0;">'
            f'<div style="color:#FBBF24;font-weight:700;margin-bottom:3px;">⚠️ Scan incomplete</div>'
            f'<div style="color:#A0AEC0;font-size:0.85rem;">{esc(_notice)}</div></div>',
            unsafe_allow_html=True,
        )
    _summary = scan_summary(contra_status)
    if _summary:
        st.markdown(
            f'<p style="color:#718096;font-size:0.75rem;margin:2px 0 8px 0;">{esc(_summary)}</p>',
            unsafe_allow_html=True,
        )

    if not contradictions:
        if _unique_count >= 2 and _notice:
            pass        # the warning above already says why the list is empty
        elif _unique_count >= 2 and contra_status.get("scanned") and _scope_key():
            st.markdown("""
            <div class="empty-state">
                <div class="empty-icon">✅</div>
                <p style="color:#A0AEC0;">No contradictions between the chosen PDFs.<br>
                (The scan compares every pair of PDFs; only the chosen ones are shown.)</p>
            </div>
            """, unsafe_allow_html=True)
        elif _unique_count >= 2 and contra_status.get("scanned"):
            st.markdown("""
            <div class="empty-state">
                <div class="empty-icon">✅</div>
                <p style="color:#A0AEC0;">No contradictions found.<br>
                Every passage comparison in the last scan completed.</p>
            </div>
            """, unsafe_allow_html=True)
        elif _unique_count >= 2:
            st.markdown("""
            <div class="empty-state">
                <div class="empty-icon">⏳</div>
                <p style="color:#A0AEC0;">No scan has finished yet.<br>
                Results appear automatically after indexing 2+ PDFs.</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown(
            f'<p style="color:#4A5568;font-size:0.82rem;">'
            f'Found <b style="color:#FC8181">{len(contradictions)}</b> contradiction(s)</p>',
            unsafe_allow_html=True,
        )
        for contra in contradictions:
            conf_pct = int(contra["confidence"] * 100)
            with st.expander(f"⚡ {contra['topic']}  —  {conf_pct}% confidence", expanded=False):
                col_a, col_vs, col_b = st.columns([5, 1, 5])
                with col_a:
                    st.markdown(
                        f'<div class="citation-card">'
                        f'<div class="citation-title">📄 {esc(contra["doc_a"])}</div>'
                        f'<div class="citation-text">"{esc(contra["text_a"])}"</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with col_vs:
                    st.markdown(
                        '<div style="text-align:center;padding-top:20px;color:#FC8181;font-weight:bold;">VS</div>',
                        unsafe_allow_html=True,
                    )
                with col_b:
                    st.markdown(
                        f'<div class="citation-card" style="border-left-color:#FC8181;">'
                        f'<div class="citation-title" style="color:#FC8181;">📄 {esc(contra["doc_b"])}</div>'
                        f'<div class="citation-text">"{esc(contra["text_b"])}"</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    f'<p style="color:#718096;font-size:0.83rem;margin-top:8px;">'
                    f'💬 {esc(contra["explanation"])}</p>',
                    unsafe_allow_html=True,
                )
                if contra.get("doc_id_a") and st.toggle(
                    "🔍 Show both sentences on their PDF pages", key=f"contra_view_{contra['id']}"
                ):
                    view_a, view_b = st.columns(2)
                    for col, doc_key, text_key in ((view_a, "doc_id_a", "text_a"), (view_b, "doc_id_b", "text_b")):
                        quote, page = split_page_tag(contra[text_key])
                        with col:
                            if page:
                                show_pdf_page(doc_id=contra[doc_key], quote=quote, page=page)
                            else:
                                st.caption("No page number was stored for this sentence.")


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — KNOWLEDGE GAPS
# ════════════════════════════════════════════════════════════════════════════
with tab_gaps:
    st.markdown("### 🔍 Knowledge Gap Finder")
    st.markdown(
        '<p style="color:#4A5568;font-size:0.85rem;">'
        "Identifies important topics your documents don't cover — "
        "so you know what to research next."
        "</p>",
        unsafe_allow_html=True,
    )

    _gaps_docs = _get_docs(st.session_state["project_id"])
    _gaps_indexed = [d for d in _gaps_docs if d["status"] == "indexed"]
    if not _gaps_indexed:
        st.markdown(
            '<div style="background:#1A1000;border:1px solid #7C4A00;border-left:4px solid #FBBF24;'
            'border-radius:8px;padding:14px 18px;">'
            '<div style="color:#FBBF24;font-weight:700;">⚠️ No indexed documents</div>'
            '<div style="color:#A0AEC0;font-size:0.85rem;margin-top:4px;">'
            'Upload and index at least 1 PDF first, then come back here.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        _scope_banner("Gaps in the chosen PDFs only")
        if _scope_key():
            # A run on chosen PDFs is kept here, not saved over the all-PDF results.
            if st.button("🔍 Find gaps in the chosen PDFs", key="run_gaps_chosen"):
                with st.spinner("Analysing the chosen PDFs… (15-30s)"):
                    _items = api.run_gaps(st.session_state["project_id"], _scope_doc_ids())
                if not _remember_ai_error("gaps"):
                    st.session_state["gaps_chosen"] = {"key": _scope_key(), "items": _items}
                st.rerun()
        # Results are written to the DB automatically after indexing — always read them fresh
        elif st.button("🔄 Re-analyse Gaps", use_container_width=False, key="run_gaps"):
            with st.spinner("Re-analysing document coverage… (15-30s)"):
                api.run_gaps(st.session_state["project_id"])
            _remember_ai_error("gaps")
            _get_gaps.clear()
            st.rerun()

    if _scope_key():
        _chosen = st.session_state.get("gaps_chosen") or {}
        gaps = _chosen.get("items", []) if _chosen.get("key") == _scope_key() else []
    else:
        gaps = _get_gaps(st.session_state["project_id"]) if _gaps_indexed else []

    _show_ai_error("gaps")
    if not gaps and _gaps_indexed and _scope_key():
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🔍</div>
            <p style="color:#A0AEC0;">No gaps for the chosen PDFs yet.<br>
            Click "Find gaps in the chosen PDFs".</p>
        </div>
        """, unsafe_allow_html=True)
    elif not gaps and _gaps_indexed:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🔍</div>
            <p style="color:#A0AEC0;">No gaps found yet.<br>
            Results appear automatically after indexing.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        for i, gap in enumerate(gaps, 1):
            st.markdown(
                f'<div class="citation-card" style="border-left-color:#FBBF24;">'
                f'<div class="citation-title" style="color:#FBBF24;">🔍 {i}. {esc(gap["topic"])}</div>'
                f'<div class="citation-text" style="color:#A0AEC0;margin-top:6px;">{esc(gap["description"])}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — SMART QUESTIONS
# ════════════════════════════════════════════════════════════════════════════
with tab_questions:
    st.markdown("### 💡 Smart Question Generator")
    st.markdown(
        '<p style="color:#4A5568;font-size:0.85rem;">'
        "Type a topic and get 5 smart questions tailored to your documents."
        "</p>",
        unsafe_allow_html=True,
    )

    _q_docs = _get_docs(st.session_state["project_id"])
    _q_indexed = [d for d in _q_docs if d["status"] == "indexed"]

    if not _q_indexed:
        st.markdown(
            '<div style="background:#1A1000;border:1px solid #7C4A00;border-left:4px solid #FBBF24;'
            'border-radius:8px;padding:14px 18px;">'
            '<div style="color:#FBBF24;font-weight:700;">⚠️ No indexed documents</div>'
            '<div style="color:#A0AEC0;font-size:0.85rem;margin-top:4px;">'
            'Upload and index at least 1 PDF first, then generate questions.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        q_topic = st.text_input(
            "Focus on a specific topic (optional)",
            placeholder="e.g. climate change, World War II, financial risk, chapter 3…",
            key="q_topic_input",
        )
        _scope_banner("Questions from the chosen PDFs only")
        if st.button("✨ Generate Smart Questions", use_container_width=False, key="run_questions"):
            with st.spinner(f"Generating questions{' about: ' + q_topic if q_topic else ''}… (15-30s)"):
                questions = api.run_questions(st.session_state["project_id"], topic=q_topic,
                                              doc_ids=_scope_doc_ids())
            if not _remember_ai_error("questions"):      # a failed run keeps the old questions
                st.session_state["questions_cache"] = questions
                st.session_state["questions_topic"] = q_topic
                st.session_state["questions_scope"] = _scope_key()
            st.rerun()

    _show_ai_error("questions")
    questions = st.session_state.get("questions_cache") or []

    if not questions and _q_indexed:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">💡</div>
            <p style="color:#A0AEC0;">No questions generated yet.<br>
            Type a topic above and click Generate.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        if questions:
            _stale_note(st.session_state.get("questions_scope"))
        topic_label = st.session_state.get("questions_topic", "")
        if topic_label:
            st.markdown(
                f'<div style="color:#6C63FF;font-size:0.82rem;font-weight:600;margin:4px 0 14px;">'
                f'📌 Questions about: {esc(topic_label)}</div>',
                unsafe_allow_html=True,
            )

        for idx, q in enumerate(questions, start=1):
            col_q, col_ask = st.columns([8, 2])
            with col_q:
                st.markdown(
                    f'<div style="background:#141824;border:1px solid #1E2535;'
                    f'border-left:4px solid #6C63FF;border-radius:8px;'
                    f'padding:12px 16px;margin:5px 0;display:flex;gap:12px;align-items:flex-start;">'
                    f'<span style="color:#6C63FF;font-weight:800;font-size:1rem;min-width:22px;">{idx}.</span>'
                    f'<span style="color:#CBD5E0;font-size:0.9rem;line-height:1.55;">{esc(q["question"])}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with col_ask:
                if st.button("Ask →", key=f"ask_{q['id']}"):
                    with st.spinner("Getting answer…"):
                        st.session_state["messages"].append({
                            "role": "user", "content": q["question"]
                        })
                        try:
                            resp = api.query_stream(
                                q["question"],
                                st.session_state["project_id"],
                                st.session_state["session_id"],
                                doc_ids=_scope_doc_ids(),
                            )
                            full_answer, metadata = api.parse_stream(resp)
                        except Exception as e:
                            full_answer = f"⚠️ Error: {e}"
                            metadata = {}
                        st.session_state["messages"].append({
                            "role": "assistant",
                            "content": full_answer,
                            "meta": metadata,
                        })
                    _remember_chat()
                    st.toast("Answer ready! Click the 💬 Chat tab.", icon="✅")
                    st.rerun()



# ════════════════════════════════════════════════════════════════════════════
# TAB 6 — PROACTIVE INSIGHTS
# ════════════════════════════════════════════════════════════════════════════
with tab_insights:
    st.markdown("### 🔮 Proactive Insight Engine")
    st.markdown(
        '<p style="color:#4A5568;font-size:0.85rem;">'
        "Surfaces non-obvious patterns, trends, and anomalies you might not think to ask about."
        "</p>",
        unsafe_allow_html=True,
    )

    _ins_docs = _get_docs(st.session_state["project_id"])
    _ins_indexed = [d for d in _ins_docs if d["status"] == "indexed"]

    if not _ins_indexed:
        st.markdown(
            '<div style="background:#1A1000;border:1px solid #7C4A00;border-left:4px solid #FBBF24;'
            'border-radius:8px;padding:14px 18px;">'
            '<div style="color:#FBBF24;font-weight:700;">⚠️ No indexed documents</div>'
            '<div style="color:#A0AEC0;font-size:0.85rem;margin-top:4px;">'
            'Upload and index at least 1 PDF first, then mine insights.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        i_topic = st.text_input(
            "Focus on a specific topic (optional)",
            placeholder="e.g. economic impact, historical events, key findings, chapter 5…",
            key="i_topic_input",
        )
        _scope_banner("Insights from the chosen PDFs only")
        if st.button("🔮 Mine Insights", use_container_width=False, key="run_insights"):
            with st.spinner(f"Analysing for hidden patterns{' about: ' + i_topic if i_topic else ''}… (15-30s)"):
                insights = api.run_insights(st.session_state["project_id"], topic=i_topic,
                                            doc_ids=_scope_doc_ids())
            if not _remember_ai_error("insights"):       # a failed run keeps the old insights
                st.session_state["insights_cache"] = insights
                st.session_state["insights_topic"] = i_topic
                st.session_state["insights_scope"] = _scope_key()
            st.rerun()

    _show_ai_error("insights")
    insights = st.session_state.get("insights_cache") or []

    if not insights:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🔮</div>
            <p style="color:#A0AEC0;">No insights mined yet.<br>
            Click "Mine Insights" after indexing documents.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        _stale_note(st.session_state.get("insights_scope"))
        type_meta = {
            "pattern": ("🔄", "#6C63FF"),
            "trend":   ("📈", "#4ADE80"),
            "anomaly": ("⚠️",  "#FC8181"),
        }

        for insight in insights:
            icon, color = type_meta.get(insight["insight_type"], ("💡", "#00D4FF"))
            supporting = esc(", ".join(insight.get("supporting_docs", [])))
            st.markdown(
                f'<div class="citation-card" style="border-left-color:{color};margin-bottom:10px;">'
                f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">'
                f'  <span style="font-size:1.1rem;">{icon}</span>'
                f'  <span style="color:{color};font-weight:700;font-size:0.9rem;">{esc(insight["title"])}</span>'
                f'  <span style="background:{color}20;color:{color};border-radius:10px;'
                f'    padding:1px 8px;font-size:0.7rem;">{esc(insight["insight_type"].upper())}</span>'
                f'</div>'
                f'<div style="color:#A0AEC0;font-size:0.85rem;line-height:1.5;">{esc(insight["description"])}</div>'
                f'{"<div style=color:#4A5568;font-size:0.75rem;margin-top:6px;>📄 " + supporting + "</div>" if supporting else ""}'
                f'</div>',
                unsafe_allow_html=True,
            )


# ════════════════════════════════════════════════════════════════════════════
# TAB 7 — DOCUMENT EVOLUTION TIMELINE
# ════════════════════════════════════════════════════════════════════════════
with tab_timeline:
    st.markdown("### 📅 Document Evolution Timeline")
    st.markdown(
        '<p style="color:#4A5568;font-size:0.85rem;">'
        "See how research findings and methodologies evolved chronologically across your documents."
        "</p>",
        unsafe_allow_html=True,
    )

    _scope_banner("Timeline of the chosen PDFs only")
    if st.button("📅 Build Timeline", use_container_width=False, key="run_timeline"):
        with st.spinner("Building timeline… (may take 20-40s for many documents)"):
            timeline_events = api.get_timeline(st.session_state["project_id"], _scope_doc_ids())
        if api.last_timeline_error:                      # a failed run keeps the old timeline
            st.warning(f"**The AI could not run.** {api.last_timeline_error}", icon="⚠️")
        else:
            st.session_state["timeline_events"] = timeline_events
            st.session_state["timeline_scope"] = _scope_key()
            if not timeline_events:
                st.warning("No timeline events were produced.")

    # Display cached timeline if available
    timeline_events = st.session_state.get("timeline_events", [])
    if timeline_events:
        _stale_note(st.session_state.get("timeline_scope"))

    if not timeline_events:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">📅</div>
            <p style="color:#A0AEC0;">No timeline built yet.<br>
            Click "Build Timeline" after indexing documents.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        importance_colors = {"high": "#FC8181", "medium": "#FBBF24", "low": "#4A5568"}

        current_year = None
        for event in timeline_events:
            year = event.get("year", "Unknown")

            # Year header
            if year != current_year:
                current_year = year
                st.markdown(
                    f'<div style="background:linear-gradient(90deg,#6C63FF20,transparent);'
                    f'border-left:4px solid #6C63FF;padding:8px 16px;margin:20px 0 10px;'
                    f'border-radius:0 8px 8px 0;">'
                    f'<span style="color:#818CF8;font-weight:800;font-size:1.1rem;">{esc(year)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            color = importance_colors.get(event.get("importance", "medium"), "#4A5568")

            # Where the year came from (the backend works it out from the document itself)
            if year == "Undated":
                year_note = "no publication date found in the document"
            else:
                year_note = f"year from {event.get('year_source') or 'the document'}"
                if event.get("year_confidence") == "low":
                    year_note += " · low confidence"
            year_tip = esc(event.get("year_evidence", ""))
            page_note = f" · p. {int(event['page'])}" if isinstance(event.get("page"), int) else ""

            st.markdown(
                f'<div style="display:flex;gap:12px;margin:6px 0 6px 20px;">'
                f'  <div style="width:3px;background:{color};border-radius:2px;flex-shrink:0;"></div>'
                f'  <div class="citation-card" style="border-left:none;flex:1;margin:0;'
                f'       border-left-color:transparent;">'
                f'    <div style="color:#4A5568;font-size:0.73rem;margin-bottom:3px;" title="{year_tip}">'
                f'      📄 {esc(event["filename"])}{page_note} · <span style="color:#718096;">{esc(year_note)}</span>'
                f'    </div>'
                f'    <div style="color:#CBD5E0;font-size:0.88rem;">{esc(event["claim"])}</div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ════════════════════════════════════════════════════════════════════════════
# TAB 8 — QUALITY CHECK (report card) · developer mode only (?dev=1)
# ════════════════════════════════════════════════════════════════════════════
def _wait_for_job(job_id: str, label: str, max_seconds: int = 1800) -> dict:
    """Show a progress bar until a background job ends; returns its last status."""
    bar = st.progress(0, text=label)
    start = time.time()
    status = {}
    while time.time() - start < max_seconds:
        status = api.get_job_status(job_id)
        if status.get("status") in ("completed", "failed"):
            break
        bar.progress(min(max(int(status.get("progress") or 0), 0), 100) / 100,
                     text=f"{label} · {status.get('stage') or 'working'}")
        time.sleep(1.5)
    bar.empty()
    return status


def _quality_tab():
    """The report card; drawn only in developer mode."""
    st.markdown("### 📏 Quality check")
    st.markdown(
        '<p style="color:#A0AEC0;font-size:0.85rem;">'
        "A report card for this project: a set of test questions with known answers is run "
        "through the real search and (optionally) the real answers, and scored. Run it again "
        "after any change to see whether quality went up or down.</p>",
        unsafe_allow_html=True,
    )
    _pid = st.session_state["project_id"]
    _qset = api.get_eval_questions(_pid)
    _questions = _qset.get("questions") or []
    _n_answerable = sum(1 for q in _questions if q.get("type") != "not_in_docs")

    c1, c2, c3 = st.columns(3)
    with c1:
        _make = st.button("✨ Create test questions" if not _questions else "✨ Recreate test questions",
                          width="stretch", key="eval_make",
                          help="The AI writes questions from passages spread across your PDFs, with the "
                               "facts a correct answer must contain (about 1 AI request per 4 questions).")
    with c2:
        _run_search = st.button("▶ Check search (free)", width="stretch", key="eval_search",
                                disabled=not _questions,
                                help="Runs the real search for every question. No AI requests.")
    with c3:
        _run_answers = st.button(f"▶ Check answers too (~{4 * len(_questions)} AI requests)",
                                 width="stretch", key="eval_answers", disabled=not _questions,
                                 help="Runs the whole chat pipeline for every question: about 4 AI requests each.")

    if _make:
        res = api.create_eval_questions(_pid)
        if res.get("error"):
            st.error(f"Could not start: {res['error']}")
        else:
            end = _wait_for_job(res["job_id"], "Writing test questions")
            if end.get("status") == "failed":
                st.error(f"Creating the questions failed: {end.get('error', '')[:300]}")
            else:
                st.rerun()
    if _run_search or _run_answers:
        res = api.run_eval(_pid, answers=bool(_run_answers))
        if res.get("error"):
            st.error(f"Could not start: {res['error']}")
        else:
            end = _wait_for_job(res["job_id"], "Checking")
            if end.get("status") == "failed":
                st.error(f"The check failed: {end.get('error', '')[:300]}")
            else:
                st.rerun()

    if not _questions:
        st.info("No test questions yet. Create them first; you can also edit "
                f"data/eval/{_pid}/golden_set.json by hand.")
    else:
        st.caption(f"{len(_questions)} test questions ({_n_answerable} answerable from your PDFs, "
                   f"{len(_questions) - _n_answerable} that they cannot answer).")

    _rep = api.get_eval_report(_pid)
    _latest, _prev = _rep.get("latest"), _rep.get("previous_summary")
    if _latest:
        _sum = _latest["summary"]
        _change = _latest.get("change") or {}
        st.markdown(
            f'<p style="color:#718096;font-size:0.8rem;margin-top:10px;">Last run: '
            f'{esc(_latest["created_at"].replace("T", " "))} UTC · '
            f'{"search and answers" if _latest.get("with_answers") else "search only"} · '
            f'{_sum["questions"]} questions'
            + (f' · compared with the run of {esc(_latest["previous_at"].replace("T", " "))}' if _latest.get("previous_at") else "")
            + "</p>",
            unsafe_allow_html=True,
        )
        tiles = [(k, label, tip) for k, label, tip in EVAL_HEADLINE if _sum.get(k) is not None]
        for i in range(0, len(tiles), 4):
            cols = st.columns(4)
            for col, (key, label, tip) in zip(cols, tiles[i:i + 4]):
                with col:
                    delta = _change.get(key)
                    st.metric(label, pct(_sum[key]) if key != "mrr" else f"{_sum[key]:.2f}",
                              delta=(f"{delta:+.0%}" if key != "mrr" else f"{delta:+.2f}") if delta else None,
                              help=tip)
        if _sum.get("answers_failed"):
            st.warning(f"{_sum['answers_failed']} answer(s) could not run ({_sum.get('answers_failed_reason')}). "
                       "They are left out of the answer scores, not counted as wrong. Run the answer check "
                       "again when the AI is available.")
        if _sum.get("search_ms") is not None:
            st.caption(f"Average search time {int(_sum['search_ms'])} ms"
                       + (f" · average answer time {_sum['answer_ms'] / 1000:.1f} s" if _sum.get("answer_ms") else ""))

        st.dataframe(eval_rows(_latest), width="stretch", hide_index=True)

        _missed = [r for r in _latest["results"] if r.get("type") != "not_in_docs" and not r.get("rank")]
        if _missed:
            with st.expander(f"🔎 Where search missed ({len(_missed)})"):
                for r in _missed:
                    found = ", ".join(f"{short_name(t['filename'], 22)} p. {t['page']}" for t in r.get("top") or []) or "nothing"
                    st.markdown(f"**{esc(r['question'])}**  \nexpected {esc(r['doc'])} p. "
                                f"{', '.join(str(p) for p in r['pages'])} · found instead: {esc(found)}")
        if _latest.get("with_answers"):
            with st.expander("💬 The answers"):
                for r in _latest["results"]:
                    st.markdown(f"**{esc(r['question'])}**")
                    st.caption(f"Expected facts: {', '.join(r.get('facts') or []) or '— (should say it is not in the PDFs)'}")
                    st.markdown(f'<div style="color:#A0AEC0;font-size:0.85rem;margin-bottom:12px;">'
                                f'{format_answer(r.get("answer") or "")}</div>', unsafe_allow_html=True)
    elif _questions:
        st.info("No report yet: press \"Check search (free)\".")

    if _questions:
        with st.expander("📋 The test questions"):
            for q in _questions:
                where = "not in the PDFs" if q.get("type") == "not_in_docs" else f"{q.get('doc')} p. {', '.join(str(p) for p in q.get('pages') or [])}"
                facts = f" · facts: {', '.join(q.get('facts') or [])}" if q.get("facts") else ""
                st.markdown(f"- {esc(q['question'])}  \n  <span style='color:#718096;font-size:0.78rem;'>{esc(where)}{esc(facts)}</span>",
                            unsafe_allow_html=True)


if tab_quality is not None:
    with tab_quality:
        _quality_tab()
