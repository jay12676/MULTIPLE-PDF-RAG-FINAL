# DocuMind — Multi-PDF RAG System

[![Tests](https://github.com/jay12676/MULTIPLE-PDF-RAG-FINAL/actions/workflows/tests.yml/badge.svg)](https://github.com/jay12676/MULTIPLE-PDF-RAG-FINAL/actions/workflows/tests.yml)

Upload any number of PDFs from **any topic, any field, any size, any number of pages**. DocuMind breaks every PDF into chunks, stores them in a vector database, and lets you ask questions across all of them with exact citations. It also proactively finds contradictions, knowledge gaps, and patterns — without you having to ask.

> **Accepted input: PDF files only (`.pdf`)**
> Works for any topic — research, legal, finance, medical, engineering, education, business, government.
> Digital PDFs and scanned/image-based PDFs both supported.

---

## What Makes This Different From ChatPDF / NotebookLM / AskYourPDF

Every tool in the market does the same thing: upload → ask → get answer.

DocuMind adds **5 features that do not exist in any current tool**:

| Unique Feature | What it does |
|---|---|
| **Contradiction Detector** | Automatically finds where your PDFs disagree with each other |
| **Knowledge Gap Finder** | Tells you what topics your PDFs do NOT cover |
| **Smart Question Generator** | Suggests the best questions to ask your document set |
| **Document Evolution Timeline** | Shows how facts/numbers/opinions changed across documents over time |
| **Proactive Insight Engine** | Surfaces patterns across your PDFs without you asking anything |

---

## What Can You Use It For?

| Domain | Example PDFs | Example Question |
|---|---|---|
| Research & Academia | 50 research papers | "What methods were used across all studies?" |
| Legal | Contracts, agreements | "Which clauses conflict across these agreements?" |
| Finance | Annual reports 2018–2024 | "How did revenue strategy evolve over 6 years?" |
| Medical / Clinical | Clinical trial papers | "What adverse effects were reported across all trials?" |
| Engineering | Technical manuals | "What are the safety limits for component X?" |
| Education | Textbooks + notes | "Summarize all chapters that cover neural networks" |
| Business | Competitor reports | "Where do all reports agree on market trends?" |
| Government / Policy | Policy documents | "What changed between the 2020 and 2024 versions?" |

---

## Table of Contents

1. [How RAG Works in This System](#how-rag-works-chunking--storage)
2. [5 Unique Features](#5-unique-features)
   - [See the source in the PDF, tables & charts, quality check](#see-the-source-in-the-pdf-tables--charts-quality-check)
3. [Full System Architecture](#full-system-architecture)
4. [How Streamlit Talks to FastAPI](#how-streamlit-talks-to-fastapi)
5. [Streamlit UI — Screens & Components](#streamlit-ui--screens--components)
6. [Complete Backend Workflow](#complete-backend-workflow)
   - [Phase 1: Ingestion — Parse & Chunk](#phase-1-ingestion--parse--chunk)
   - [Phase 2: Storage — Embed & Index](#phase-2-storage--embed--index)
   - [Phase 3: Retrieval — Hybrid Search](#phase-3-retrieval--hybrid-search)
   - [Phase 4: Reasoning — LangGraph](#phase-4-reasoning--langgraph)
   - [Phase 5: Response — Stream to UI](#phase-5-response--stream-to-ui)
   - [Phase 6: Unique Feature Pipelines](#phase-6-unique-feature-pipelines)
7. [Scalability Design](#scalability-design)
8. [Reliability & Concurrency](#reliability--concurrency)
9. [Accuracy Safeguards](#accuracy-safeguards)
10. [Tech Stack](#tech-stack)
11. [Folder Structure](#folder-structure)
12. [API Endpoints](#api-endpoints)
13. [Setup & Run](#setup--run)
14. [Running the Tests](#running-the-tests)
15. [Known Limitations](#known-limitations)

---

## How RAG Works — Chunking & Storage

This is the foundation of the entire system. Understanding this explains why it works at any scale.

```
YOU UPLOAD A PDF
      │
      ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1 — PARSE                                                 │
│                                                                 │
│  PDF opened page by page (never fully loaded into RAM)          │
│  Each page → raw text extracted                                 │
│  Scanned page → Tesseract OCR converts image → text            │
│                                                                 │
│  Result: one long string of text per page                       │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2 — CHUNK (Break into pieces)                             │
│                                                                 │
│  Why chunk? The LLM has a limited context window.               │
│  We can't feed 500 pages at once. So we break the PDF           │
│  into small overlapping pieces called "chunks".                 │
│                                                                 │
│  Hierarchy (levels 1-3 are built; level 4 is not run):          │
│                                                                 │
│  Level 1 → 1 chunk = entire document summary                   │
│             Used for: "What is this document about?"           │
│                                                                 │
│  Level 2 → 1 chunk per section                                 │
│             (Introduction, Methods, Results, Conclusion...)     │
│             Used for: section-level questions                   │
│                                                                 │
│  Level 3 → paragraph chunks                                     │
│             512 words each, 64 word overlap                     │
│             ← this is the main retrieval unit                  │
│             Used for: most questions                            │
│                                                                 │
│  Level 4 → sentence chunks (implemented, deliberately not run)  │
│             Exact quotes are found at answer time instead       │
│                                                                 │
│  Each chunk carries:                                            │
│    doc_id, page_number, section, level, text                    │
│    section = the heading it falls under, even from a page       │
│    before ("SQL Injection Feature Engineering"); search reads   │
│    heading + text, so a list continued on a later page is found │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3 — EMBED (Convert text to numbers)                       │
│                                                                 │
│  Each chunk → fastembed (ONNX) MiniLM → 384-dim vector          │
│                                                                 │
│  "Drug X causes headache" → [0.23, -0.11, 0.87, ...]           │
│  "Medication Y leads to nausea" → [0.21, -0.09, 0.84, ...]     │
│                                                                 │
│  These two are CLOSE in vector space = semantically similar     │
│  even though they share no exact words.                         │
│                                                                 │
│  This is why RAG finds relevant content even when the           │
│  user's question uses different words than the document.        │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 4 — STORE (Persist everything)                            │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  FAISS Vector Store                                      │   │
│  │  Stores: the 384-dim vectors (embeddings)                │   │
│  │  Used for: similarity search — "find chunks closest      │   │
│  │            to the user's question in meaning"            │   │
│  │  Sharded per project, persisted to disk                  │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  SQLite / PostgreSQL                                     │   │
│  │  Stores: doc metadata + chunk text + page numbers        │   │
│  │  Used for: "which document, which page did this          │   │
│  │            chunk come from?" → citation generation       │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  BM25 Index                                              │   │
│  │  Stores: keyword frequencies per chunk                   │   │
│  │  Used for: exact keyword search (names, codes, IDs)      │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘

WHEN USER ASKS A QUESTION:
  Question → embed → search FAISS + BM25 → rerank → keep the best 6 chunks
           → retrieve chunk text from SQLite
           → send chunks + question to GROQ LLM
           → LLM answers using only those chunks
           → cites doc name + page number
```

**Key point:** The LLM never reads your full PDFs. It only reads the 6 most relevant chunks retrieved for each question. This is why it's fast and accurate regardless of how many pages or PDFs you have.

---

## 5 Unique Features

### Feature 1 — Contradiction Detector

Automatically scans all uploaded PDFs and surfaces places where they disagree.

```
Triggered: after all PDFs are indexed OR on-demand via button

Pipeline (for every pair of documents):
  1. Pick up to 40 substantial passages spread across the smaller document
     (skips thin passages, front matter, contents pages, bibliographies)
  2. For each one, find the best matching passage in the other document:
     vector search restricted to that document, then cross-encoder rerank.
     No close match on the same topic → skip it. This step uses only the
     local models, so it costs no AI-service calls.
  2b. Keep the 8 best-matched pairs: where both documents most clearly talk
     about the same thing (small bonus when both state numbers; two passages
     landing on the same counterpart are checked once). Only these 8 go to
     the AI, so the AI cost per pair stays the same as before.
  3. A strict judge decides: do the two passages answer the SAME question
     and give INCOMPATIBLE answers? History, background, criticised views
     and differences of method or scope do not count.
  4. Both quotes must appear word-for-word in the source passages.
  5. A second, skeptical reviewer must agree before anything is saved. It reads the full
     passages, not just the two sentences, and answers up to 3 times (two matching answers
     win), because one answer from the model is not always the same twice.
  6. Saved with page numbers: [p. 4] ... [p. 11]

Reliability: a busy AI service can never look like "no contradictions".
  - A short (per-minute) rate limit is waited out, up to about 100 s per call.
  - A per-day limit stops the scan at once.
  - Every comparison that could not run is counted. The tab then shows "Scan incomplete:
    N of M comparisons could not run" instead of an all-clear.
  - An incomplete scan never deletes results saved earlier; it only adds what it newly found.
  - The same finding worded differently by the model is stored once.

Output in Streamlit:

  CONTRADICTIONS FOUND IN YOUR DOCUMENTS
  ┌────────────────────────────────────────────────────────┐
  │ Topic: Market growth rate                              │
  │                                                        │
  │ report_2023.pdf (Page 4)  → "Market grew 18% in 2022" │
  │ analysis_Q4.pdf (Page 11) → "Market grew 6% in 2022"  │
  │                                                        │
  │ Likely reason: Different data sources used             │
  │ Confidence: High                                       │
  │ [View Both Passages]                                   │
  └────────────────────────────────────────────────────────┘
```

---

### Feature 2 — Knowledge Gap Finder

After ingestion, tells you what topics your documents are missing.

```
Triggered: automatically after all PDFs indexed

Pipeline:
  Extract all topics covered across all docs (using LLM)
  For each domain (auto-detected from content):
    Compare covered topics vs expected topics for that domain
    Flag what's missing

Output in Streamlit:

  KNOWLEDGE GAPS IN YOUR DOCUMENT SET
  ┌────────────────────────────────────────────────────────┐
  │ Your 12 PDFs cover well:                               │
  │   ✓ Revenue & financial performance                    │
  │   ✓ Product strategy                                   │
  │   ✓ Team & hiring                                      │
  │                                                        │
  │ Not covered in any document:                           │
  │   ✗ Regulatory / compliance risk                       │
  │   ✗ Supply chain dependencies                          │
  │   ✗ International market exposure                      │
  │                                                        │
  │ Suggested: Upload documents that cover these topics    │
  └────────────────────────────────────────────────────────┘
```

---

### Feature 3 — Smart Question Generator

After upload, generates the best questions the user can ask — before they ask anything.

```
Triggered: automatically after indexing completes

Pipeline:
  Sample chunks from all docs at Level 1 and Level 2
  Send to GROQ: "Generate 10 high-value questions a user
                 should ask about these documents"
  Categorize: comparison, factual, gap, trend questions

Output in Streamlit (shown when chat is empty):

  QUESTIONS YOUR DOCUMENTS CAN ANSWER
  ┌────────────────────────────────────────────────────────┐
  │ Comparison                                             │
  │  [How do methodologies differ across the 5 studies? →]│
  │  [Which document has the most recent data?           →]│
  │                                                        │
  │ Key Insights                                           │
  │  [What are the main risk factors across all docs?    →]│
  │  [Where do the authors most strongly agree?          →]│
  │                                                        │
  │ Not answerable (gaps in your docs)                     │
  │  [Effects beyond 2 years — not covered in your PDFs]  │
  └────────────────────────────────────────────────────────┘
```

---

### Feature 4 — Document Evolution Timeline

If PDFs span multiple years, builds a visual timeline of how something changed.

```
Triggered: user clicks "Build Timeline" in the Timeline tab

Pipeline:
  For each document, work out its publication year from the document itself
    (copyright / publication notices, a dated line on the first pages, the file name)
  Pick ~8 passages spread evenly from the start to the end of the document (doc_sampling.py),
    skipping front matter, contents, reference lists and index pages
  Ask GROQ for 3-4 key claims drawn from those passages, each with the page it comes from
    (the year is given, not guessed)
  Sort by year, de-duplicate, and show where each year and each claim came from
  A document with no date evidence is shown as "Undated", never given its upload year

Output in Streamlit:

  EVOLUTION: "Remote Work Policy"
  ┌────────────────────────────────────────────────────────┐
  │                                                        │
  │  2019 ──●── "Full-time office mandatory"               │
  │              policy_2019.pdf · Page 3                  │
  │          │                                             │
  │  2020 ──●── "WFH allowed temporarily (COVID)"          │
  │              policy_2020.pdf · Page 1                  │
  │          │                                             │
  │  2022 ──●── "Permanent hybrid — 3 days office"         │
  │              policy_2022.pdf · Page 5                  │
  │          │                                             │
  │  2024 ──●── "Full return to office required"           │
  │              policy_2024.pdf · Page 2                  │
  │                                                        │
  │  KEY SHIFT: Complete reversal of 2020 policy by 2024   │
  └────────────────────────────────────────────────────────┘
```

---

### Feature 5 — Proactive Insight Engine

Automatically surfaces patterns across all PDFs — no question needed.

```
Triggered: runs once after all PDFs are indexed

Pipeline:
  Sample chunks across all documents
  Run LangGraph pattern-finding loop:
    Node 1: Extract key claims from each document
    Node 2: Find recurring themes across docs
    Node 3: Find anomalies (things mentioned in only 1 doc)
    Node 4: Find trends (things increasing/decreasing over docs)
    Node 5: Format as insight cards

Output in Streamlit (shown in dashboard on first load):

  INSIGHTS FROM YOUR 15 DOCUMENTS
  ┌────────────────────────────────────────────────────────┐
  │ Pattern found in 12/15 docs                            │
  │ "AI investment" mentioned as increasing in all         │
  │  competitor reports — but no specific budget cited     │
  │                                                        │
  │ Trend across years                                     │
  │ Supply chain risk mentioned heavily in 2022–2023 docs, │
  │ absent from 2024 docs — issue likely resolved          │
  │                                                        │
  │ Anomaly                                                │
  │ Only report_outlier.pdf claims market share declined — │
  │ all other 14 docs say it grew                          │
  └────────────────────────────────────────────────────────┘
```

---

## See the source in the PDF, tables & charts, quality check

### Click a citation, see the sentence highlighted in the PDF

Every source card under an answer has a **🔍 Show it on the PDF page** switch. It opens the
real page of the PDF with the quoted sentence highlighted in yellow, so you can check the
answer against the original in one click. Contradiction cards have the same switch, which shows
both sentences on their pages side by side.

```
How the sentence is found on the page (app/retrieval/page_view.py)
  1. Read the page word by word, with each word's position (PyMuPDF)
  2. Normalise the page words and the quote the same way: case, punctuation, PDF ligatures,
     and words the PDF split over two lines ("con-" + "tent" -> "content")
  3. difflib finds the runs of words they share, in order. Only runs of 3+ words count, so a
     common word such as "the" elsewhere on the page is never highlighted on its own.
     Small gaps (a word the model changed) are filled, so it reads as one passage.
  4. Matched words are merged into one rectangle per line and drawn as a highlight
  5. Weak match on the cited page? The next and previous pages are tried (a passage can run on)
Table / figure sources: their region is stored with the chunk, so it is outlined in orange.
Scanned pages have no text layer: the page is shown and the app says it cannot mark it.
```

`GET /chunks/{chunk_id}/page-image?quote=...` returns the PNG (headers say which page, whether
the text or a region was marked, and how much of the quote matched). Rendering happens on the
backend, so the browser never needs direct access to the PDF files.

### Section headings help search

A section often continues on the next page, and that page alone never says what it is about.
The SQL injection features of the Wazuh PDF start on page 12 under *"15. SQL Injection Feature
Engineering"*; page 13 is only a list (`special_character_ratio`, `encoding_ratio`, ...), so
search ranked a page that merely says "SQL Injection modeling" above it, and the question
"What are three example features for SQL Injection modeling?" missed.

Now every paragraph chunk remembers the heading it falls under (`app/ingestion/chunker.py`),
and search reads **heading + text**: the vectors, the keyword index and the re-ranker. The
stored text, citations and answers are unchanged, and the AI is told the heading too.

| Detail | Rule |
|---|---|
| What counts as a heading | Known names ("Introduction", "Methods") and numbered titles: `15. SQL Injection Feature Engineering`, `3.2.1 Interventions as Variables`, `Chapter 4 ...` |
| What does not | List items written as sentences, formula lines (`2. Z d-separates X from Y`), footnotes (`12 Here ...`), dates, addresses, labels ending in ":" |
| How far it reaches | Until the next heading, at most 4 pages without being seen again (books repeat it at the top of the pages) |
| Not added to search | Generic names ("Introduction", "Results", "Conclusions") and References / Bibliography: they say nothing about the content |
| Older uploads | Upgraded once by themselves when the worker starts (`add_section_headings`): only changed chunks are re-embedded, chunk ids stay the same, no AI requests. Took 20 s for all 7 PDFs. |

Measured with the free search check on the 2 Wazuh PDFs (9 test questions):

| Score | Before | After |
|---|---|---|
| Search finds the right page | 86% | **100%** |
| ...as the very first result | 43% | **57%** |
| Ranking quality (MRR) | 0.64 | **0.75** |
| Key facts in the evidence | 86% | **100%** |

The 5-PDF project stayed at 100% on every score. ("First result" stays below 100% because the
two Wazuh PDFs are two versions of one document: the twin page in the other PDF often comes first.)

### Questions about a page or slide

Search finds passages by meaning, and "page 20" means nothing to it: *"What does the chart on
page 5 show?"* could miss page 5. Now a question that names a page or slide (`page 20`, `p. 14`,
`slide 12`, `pages 3-5`, `pages 3 and 7`) puts that page's own passages first, text, tables and
charts, best first (at most 4 of the 6 evidence slots), with the best of the normal search behind
them (`pages_in_question` in `app/reasoning/nodes/retriever_node.py`). It stays inside the PDFs
ticked in "Use these PDFs". More than 5 pages ("pages 1-300") is not treated as a page question.

Checked on the LPCMCI slides: *"What does the chart on page 5 show?"* now describes the slide's
globe-and-three-time-series diagram, citing page 5 twice, with 85% confidence.

**Printed numbers, not just PDF positions.** The number printed on a page is often not its place
in the PDF: Pearl's book page 1 is PDF page 23, and LPCMCI's slide 10 is PDF pages 21-24 (title
and section slides have no number, and an animation repeats a slide over several pages). Each
document's printed numbers are worked out once in the background, with no AI
(`app/ingestion/page_numbers.py`): from the PDF's own page labels when it has them (books), else
from a number standing alone in the top or bottom margin (slides), kept only when enough pages
have one and they mostly go up. Older uploads get it when the worker starts (7 PDFs in a few
seconds: Pearl 464 of 487 pages, LPCMCI 28 of 35, the decks 9 of 10). "Slide 10" then means the
slide that says 10; "page 20" tries both the printed page 20 and PDF page 20. The evidence the AI
reads says *"Page 21 (printed number 10)"*, so it can answer in your numbers. Checked live:
*"Explain slide 10"* on LPCMCI cited PDF pages 21-24, the four builds of slide 10, at 80%
confidence.

**Asking only "what is on page N?"** Such a question names no topic, so the normal search found
only noise (figure captions containing the word "page"), and the answer said "not covered" at 20%
even though book page 1 was found. Now a question about a page or slide with no other topic
(`is_page_only`) gets that page and the PDF page right after it (its text often continues), and no
search filler. The AI is also told what *"printed number"* means: "slide N" is the slide printed N;
"page N" can be the PDF page or the printed page, and it says which is which. Checked live:
*"What is on page 1?"* on Pearl now answers *"Page 1 contains the opening of Chapter One…"*,
citing PDF page 23, 85% confidence (was "I couldn't find this", 20%).

**Section labels stop after 4 pages too.** A known section name ("Introduction", "Bibliography")
used to label every later page until the next one: a book's table of contents lists
"Bibliography", so Pearl's pages 17-65, Chapter 1 included, were labelled "bibliography". The
label now stops after 4 pages, like headings. Older documents were corrected once when the worker
started (Pearl: 541 labels, LPCMCI 29), without re-embedding: these labels are not part of the
search text. The free search check stayed at 100%.

Slides, and many PDFs, never write "Figure 3" (LPCMCI has no figure numbers at all), so
*"What does figure 3 say?"* cannot be answered. The "not in your PDFs" warning then says so and
suggests asking about the page instead.

**Short slides are searchable on their own.** A page became a search passage only with more than
20 words, so a slide with a title and a few bullets had none: its text sat inside a neighbouring
section and *"What does slide 3 show?"* could not find it. Now a page's text is kept from 4 words
when it is the page's only passage (`MIN_PAGE_WORDS` in `app/ingestion/chunker.py`). Documents
uploaded before were brought up to date once when the worker started (`plan_short_pages`, part
of the one-time upgrade): only the missing short pages were embedded and added, nothing else
changed (LPCMCI 2 slides, Pearl 1 page). The free search check stayed at 100%.

### Word, PowerPoint, Excel, CSV and text files

Besides PDFs, the uploader takes **Word (.docx)**, **PowerPoint (.pptx)**, **Excel (.xlsx)**,
**CSV** and **text (.txt, .md)** files. Each is turned into a PDF the moment it arrives
(`app/ingestion/convert.py`, with python-docx, python-pptx and openpyxl, no AI), so everything
after that, search, citations, page view, tables and charts, page and slide questions, works
exactly as for a PDF:

| File | What the PDF keeps |
|---|---|
| Word | headings, paragraphs (bold and italic), bullet lists, tables and pictures, in order |
| PowerPoint | **one page per slide** with the slide number in the corner, so "slide 7" is page 7: title, text with bullet levels, tables, pictures, the data of charts as a table (so the numbers are searchable) and the speaker notes. A crowded slide is shrunk to fit its page |
| Excel | every sheet starts on a new landscape page, as a table with "Sheet: name" above it; the values Excel last calculated (not the formulas), dates as 2026-03-31; empty rows and sheets are skipped; at most 3000 rows a sheet (a note says when more were left out) |
| CSV | the same, as one sheet; comma, semicolon or tab is found by itself |
| Text | the text, paragraph by paragraph (UTF-8, else Windows-1252) |

The type is decided from the file name and its first bytes, not from what the browser says. The
same file uploaded twice is still a duplicate (its original bytes are compared). A file that
cannot be used is listed with the reason, for example *"old .doc format: save it as .docx and
upload that"* or *"could not read this .docx file"*. Checked live: a 4-slide deck answered *"What
does slide 3 show?"* with the chart's numbers, citing slide 3 (81%), and a Word report answered
*"By how much did sales grow?"* with "12 percent" (84%), and an Excel file answered *"What were the
Q2 sales in the North region?"* with "140.5".

Not covered: old binary .doc / .ppt / .xls files (rejected with "save it as .docx / .pptx /
.xlsx"), and the exact look of a slide (positions, colours and drawn shapes are not kept, only
their content).

### Tables and charts are read, not lost

Plain text extraction turns a table into a stream of cell values and a chart into a few axis
labels. `app/ingestion/visuals.py` makes each table and figure a **chunk of its own**:

| | How it is read | What is stored |
|---|---|---|
| **Table** (ruled lines) | PyMuPDF table detection; empty "ghost" columns dropped | A Markdown table (header row, columns), split every 30 rows with the header repeated, plus its "Table 3: ..." caption |
| **Figure** (chart, diagram, picture) | Pictures and clusters of vector drawings, ignoring icons and lines; a slide whose visuals cover most of the page is read as one | A description from an image-reading model (`VISION_MODEL`, default `qwen/qwen3.8-27b`): kind of chart, labels, key numbers, the takeaway; plus the caption |

So a question like *"What was the outcome of the finer-grained data experiment?"* finds the table
row, and the answer can show it as a real table. The citation outlines the table on the page.

Cost and limits:
- **The upload does not wait for it.** The text is indexed first; tables and figures are read
  next in the background (`read_visuals` task), and their chunks are added when ready.
- **The image model has its own limits** (on the free tier about 7,000 image tokens a minute,
  so 3-4 pictures a minute, and a daily cap). Per-minute limits are waited out; at most
  `MAX_VISION_FIGURES` (30) figures per document go to the model, the largest first.
- **Nothing is lost when the model is unavailable**: the figure's text is read with Tesseract
  OCR instead (free, local). A picture the model calls decorative is dropped.
- **Identical copies reuse the work**: a copy of an already-read PDF gets the same table and
  figure chunks without any AI call.
- PDFs uploaded before this feature have a **📊 Read tables & charts** button in the sidebar.
- **Reading again only improves things.** When some charts got only OCR text (the image model
  was busy), the sidebar says how many and shows **✨ Describe them properly**. It sends only
  those charts to the image model; charts that already have a good description are not read
  again (no AI requests spent on them), and an OCR chunk is replaced only when the model now
  really describes the chart. If the model is still busy, the old chunk stays as it was, so a
  second reading can never make a document worse. New tables or figures found on the way are
  added, and the indexes are rebuilt once. The document list reports this as `visuals_weak`.
- **Weak charts are fixed by themselves every night.** At 02:30 India time (21:00 UTC) the
  worker's timetable runs `improve_weak_charts`: it does the same safe "Describe them properly"
  for every document that still has weak charts, fewest first, up to 30 charts a document. It
  stops as soon as the image model says its day is used up and goes on the next night, until
  every chart is described, so nobody has to click anything. `AUTO_IMPROVE_CHARTS=false` turns
  it off. The button still works for doing it right away.
- **The sidebar says when the image model's day is used up.** The worker records it in Redis
  (`vision:daily_limit_at`) and `GET /ai/status` reports it as `vision.daily_limit`, so under
  each document with weak charts the sidebar shows *"⏳ The image model has used up its daily
  requests (N min ago)… they are described properly by themselves the next night."* The notice goes away as
  soon as the model describes a picture again, or by itself after 12 hours.
- **The sidebar updates by itself.** While a reading runs, the sidebar checks every 5 seconds and
  redraws once when it finishes (it used to keep saying "Reading…" until the next click).
  **↻ Try again** appears only when a reading has run for over 30 minutes and probably stopped
  (`visuals_started`, `visuals_stuck` in the document list); during a normal reading it looked
  like an error.

Measured on the internship deck: 2 tables and 9 slide visuals, all 9 described by the model,
in 143 s. The table on slide 9 became a 5-row, 3-column Markdown table.

### Quality check (internal: developer mode only)

A report card for the project, so "does it work?" has a number, and a change that makes
things worse shows up at once. It is a developer tool, so everyday users never see it: the
📏 Quality tab appears only when the address ends in `?dev=1`
(`http://localhost:8501/?dev=1`), and the checks below also run by themselves.

```
1. Test questions (data/eval/<project>/golden_set.json)
   "✨ Create test questions": passages are taken from across every PDF, the AI writes one
   self-contained question per passage plus 1-3 key facts copied word for word from it.
   A question is kept only if its facts really are in the passage and it does not say
   "this passage" / "the author". Two questions the PDFs cannot answer are added.
   You can edit the file by hand.

2. "▶ Check search (free)": every question goes through the real search
   (hybrid + re-ranker, exactly what the chat uses). No AI requests.
     Search finds the right page    the right PDF + page is among the 6 passages the AI gets
     ...as the very first result    it is ranked first
     Ranking quality (MRR)          1 = always first, 0.5 = always second, 0 = missed
     Key facts in the evidence      the expected facts appear in the passages found

3. "▶ Check answers too": the whole pipeline (about 4 AI requests a question)
     Answers state the key facts    exact match of the facts (numbers must match exactly)
     Answers cite the right page    a citation points to the page the question came from
     Answers backed by the PDFs     the confidence check did not flag it
     Says "not in your PDFs"        for the questions the PDFs cannot answer

4. Each run is saved (the newest 20 kept) and compared with the previous one: the tiles show
   the change. An answer that could not run (AI limit reached) is reported as such and left
   out of the scores, never counted as wrong; the check stops asking after a daily limit.
```

Facts are matched exactly instead of asking an AI judge, so the answer check is free to score,
repeatable, and cannot be talked into a wrong verdict. Command line:
`python -m app.evaluation.runner --project default_project [--answers] [--generate]`.

Measured on the 5 PDFs: 13 test questions (11 answerable). Search found the right page as the
**first** result for all 11. Questions written from a passage share its wording, which makes
them easier than real users' questions, so treat 100% as "nothing broken", and add your own
harder questions to the file to measure more.

### RAGAS check (internal, automatic)

[RAGAS](https://docs.ragas.io) is the standard way to score a RAG app. It runs as an internal
service: there is no button for it, and nothing about it is shown to users.

```
For a few answerable test questions (5 by default, taken in turn from each PDF), the real
chat pipeline answers, and an AI judge marks the answer against the 6 passages it was given
and the reference answer from the test questions:

  Faithfulness        every claim in the answer comes from the passages (nothing made up)
  Answer relevancy    the answer addresses the question that was asked
  Context precision   the passages found are useful, the useful ones ranked first
  Context recall      the passages hold everything the reference answer needs

Judge: RAGAS_JUDGE_MODEL (default openai/gpt-oss-20b). Groq counts limits per model, so
judging (~12 requests a question) does not use the main model's daily requests; the answers
being judged still cost ~4 main-model requests each. Answer relevancy compares texts with the
app's own embedding model (local, free), from 3 guesses of the question per answer.
```

Run it by hand: `docker compose exec backend python -m app.evaluation.ragas_eval --project default_project [--limit 3]`.
Reports are kept in `data/eval/<project>/ragas/` (newest 20). It is also available as an
internal API (`POST /eval/ragas/run`, `GET /eval/ragas`), with no button in the UI.

Measured on 2 questions of the 5 PDFs: faithfulness 1.00, context precision 1.00, context
recall 1.00, answer relevancy 0.70 (one answer 1.00, one 0.39; see Known Limitations).

**What runs by itself** (the worker's built-in timetable; `AUTO_QUALITY_CHECKS=false` turns it off):

| When | Check | AI requests |
|---|---|---|
| Every night, 02:00 India time (20:30 UTC) | Search check of every project that has test questions | none |
| 5 minutes after PDFs are uploaded (once per burst) | Search check: did the new PDFs make search worse for the old questions? | none |
| Every Sunday, 03:00 India time | RAGAS check (5 questions a project) | ~20 main + ~60 judge |
| Every night, 02:30 India time (21:00 UTC) | Weak charts described properly (`AUTO_IMPROVE_CHARTS`) | image model, until its daily limit |

**Warnings only when something gets worse:** a score that drops by 10 points or more since
the previous run is written to the worker log and to `data/eval/alerts.log`. Only **complete**
runs are compared, and only with the last complete run: when an AI limit cuts a run short (a
question or a score is missing), the report says "Incomplete run: not compared", raises no
alert, and is not used as the comparison point next week. This stops false alarms.

```
docker compose logs worker | grep "QUALITY ALERT"
cat data/eval/alerts.log
2026-12-27 21:41 UTC [default_project] RAGAS: Faithfulness (answer sticks to the PDFs) dropped from 0.95 to 0.70
```

---

## Full System Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                    STREAMLIT FRONTEND  (port 8501)                       │
│                                                                          │
│  ┌────────────────┐  ┌──────────────────┐  ┌────────────────────────┐   │
│  │  SIDEBAR       │  │  CHAT INTERFACE  │  │  UNIQUE FEATURES PANEL │   │
│  │                │  │                  │  │                        │   │
│  │ • Project mgr  │  │ • st.chat_input  │  │ • Contradictions       │   │
│  │ • PDF uploader │  │ • Streaming resp │  │ • Knowledge Gaps       │   │
│  │ • Upload status│  │ • Citations      │  │ • Smart Questions      │   │
│  │ • Doc list     │  │ • Follow-ups     │  │ • Timeline             │   │
│  │ • Mode selector│  │ • Chat history   │  │ • Proactive Insights   │   │
│  └───────┬────────┘  └────────┬─────────┘  └──────────┬─────────────┘   │
└──────────┼────────────────────┼──────────────────────┼──────────────────┘
           │  multipart POST    │  POST + SSE stream    │  GET
           ▼                    ▼                       ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                        FASTAPI BACKEND  (port 8000)                      │
│                                                                          │
│  POST /upload        POST /query          GET /insights                  │
│  GET /jobs/{id}      GET /contradictions  GET /gaps                      │
│  GET /documents      GET /questions       POST /timeline                 │
│  DELETE /documents   POST /brief          GET /health                    │
│                                                                          │
│  ┌──────────────────────┐   ┌────────────────────────────────────────┐  │
│  │   INGESTION QUEUE    │   │   QUERY + UNIQUE FEATURES ENGINE       │  │
│  │   Celery + Redis     │   │   LangGraph graphs for:                │  │
│  │   (background jobs)  │   │   • Multi-hop Q&A                      │  │
│  └──────────┬───────────┘   │   • Contradiction detection            │  │
│             │               │   • Gap finding                         │  │
└─────────────┼───────────────│   • Insight generation                  │  │
              │               └──────────────┬─────────────────────────┘  │
              ▼                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     STORAGE LAYER (3 stores)                            │
│                                                                         │
│  ┌──────────────────┐  ┌──────────────────────┐  ┌─────────────────┐   │
│  │  FAISS           │  │  SQLite/PostgreSQL    │  │  Redis          │   │
│  │  Vector Store    │  │  Relational Store     │  │  Cache          │   │
│  │                  │  │                       │  │                 │   │
│  │ chunk embeddings │  │ documents table       │  │ query cache     │   │
│  │ 384-dim vectors  │  │ chunks table          │  │ session memory  │   │
│  │ HNSW ANN index   │  │ contradictions table  │  │ job status      │   │
│  │ sharded by proj  │  │ insights table        │  │                 │   │
│  └──────────────────┘  │ audit_log table       │  └─────────────────┘   │
│                         └──────────────────────┘                        │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## How Streamlit Talks to FastAPI

```
┌─────────────────────────────────────────────────────────────────────┐
│  ACTION                  │  STREAMLIT              │  FASTAPI        │
├──────────────────────────┼─────────────────────────┼─────────────────┤
│  User uploads PDFs       │  st.file_uploader()     │  POST /upload   │
│                          │  → multipart POST        │  → Celery jobs  │
├──────────────────────────┼─────────────────────────┼─────────────────┤
│  Progress bar            │  polls GET /jobs/{id}   │  0–100% status  │
│                          │  every 2s (st.fragment)  │  from Celery   │
├──────────────────────────┼─────────────────────────┼─────────────────┤
│  User asks question      │  st.chat_input()        │  POST /query    │
│                          │  → stream=True           │  → live SSE    │
├──────────────────────────┼─────────────────────────┼─────────────────┤
│  Contradictions tab      │  GET /contradictions    │  returns list   │
│                          │  on tab open             │  from DB        │
├──────────────────────────┼─────────────────────────┼─────────────────┤
│  Knowledge gaps tab      │  GET /gaps              │  returns list   │
├──────────────────────────┼─────────────────────────┼─────────────────┤
│  Smart questions         │  GET /questions         │  returns list   │
│  (shown on empty chat)   │  after indexing done     │  of questions  │
├──────────────────────────┼─────────────────────────┼─────────────────┤
│  Timeline query          │  GET /timeline?topic=X  │  returns        │
│                          │                          │  dated events  │
├──────────────────────────┼─────────────────────────┼─────────────────┤
│  Insights dashboard      │  GET /insights          │  returns        │
│                          │  on project load         │  insight cards │
└──────────────────────────┴─────────────────────────┴─────────────────┘
```

---

## Streamlit UI — Screens & Components

```
┌────────────────────────┬────────────────────────────────────────────────┐
│  SIDEBAR               │  TABS                                          │
│                        │  [Chat][Contradictions][Gaps][Timeline][Insights│
│  Project Selector      │  ────────────────────────────────────────────  │
│  [dropdown]            │                                                │
│  [+ New Project]       │  TAB 1 — CHAT                                  │
│                        │  ┌──────────────────────────────────────────┐  │
│  Upload PDFs           │  │  (when chat empty — Smart Questions)     │  │
│  [drag & drop]         │  │  Questions your docs can answer:         │  │
│                        │  │  [How do methodologies differ?        →] │  │
│  report.pdf      ✓     │  │  [What are the main risk factors?     →] │  │
│  manual.pdf      ✓     │  │  [Where do authors agree most?        →] │  │
│  thesis.pdf     ⟳68%   │  │──────────────────────────────────────────│  │
│                        │  │  user: Compare findings across all docs  │  │
│  Indexed Docs          │  │──────────────────────────────────────────│  │
│  report   42 pgs       │  │  assistant: [streams live...]            │  │
│  manual  210 pgs       │  └──────────────────────────────────────────┘  │
│  [Delete]              │  [Ask anything...                        ] [→] │
│                        │                                                │
│  Mode: [General ▼]     │  After answer:                                 │
│  Top-K: [20]           │  Citations · Confidence · Follow-ups           │
└────────────────────────┴────────────────────────────────────────────────┘

TAB 2 — CONTRADICTIONS
  ┌────────────────────────────────────────────────────────────────────┐
  │  3 contradictions found across your 12 PDFs          [Re-scan]    │
  │                                                                    │
  │  ▼ Market growth rate                                              │
  │    report_2023.pdf p.4  → "grew 18%"                               │
  │    analysis.pdf    p.11 → "grew 6%"                                │
  │    Likely reason: Different data sources                           │
  │                                                                    │
  │  ▼ Project timeline                                                │
  │    plan_v1.pdf p.2  → "Launch Q1 2025"                             │
  │    plan_v2.pdf p.1  → "Launch Q3 2025"                             │
  └────────────────────────────────────────────────────────────────────┘

TAB 3 — KNOWLEDGE GAPS
  ┌────────────────────────────────────────────────────────────────────┐
  │  Topics your 12 PDFs DO cover:  ✓ Revenue  ✓ Strategy  ✓ Team     │
  │  Topics NOT covered:  ✗ Compliance  ✗ Supply chain  ✗ ESG         │
  └────────────────────────────────────────────────────────────────────┘

TAB 4 — TIMELINE
  ┌────────────────────────────────────────────────────────────────────┐
  │  Topic: [type a topic...]  [Build Timeline]                        │
  │  2019 ──●── finding from oldest doc                                │
  │  2021 ──●── how it changed                                         │
  │  2024 ──●── current state                                          │
  └────────────────────────────────────────────────────────────────────┘

TAB 5 — INSIGHTS
  ┌────────────────────────────────────────────────────────────────────┐
  │  Auto-generated after upload — no question needed                  │
  │  Pattern · Trend · Anomaly cards                                   │
  └────────────────────────────────────────────────────────────────────┘
```

---

## Complete Backend Workflow

### Phase 1: Ingestion — Parse & Chunk

**Trigger:** Streamlit sends `POST /upload` → FastAPI queues one Celery job per PDF.

```
PDF received by FastAPI
        │
        ├─ Validate: a PDF (name and first bytes), or .docx / .pptx / .txt / .md
        ├─ Word / PowerPoint / text: turned into a PDF (app/ingestion/convert.py)
        ├─ Validate: can be opened by PyMuPDF (not corrupted)
        ├─ Fingerprint the bytes (SHA-256): already in this project? → skip, report under "duplicates"
        ├─ Assign document_id (UUID)
        ├─ Save to data/uploads/{doc_id}.pdf
        └─ Queue Celery task → return job_id instantly

Celery Worker picks up the job:

  Step 1.1 — Parse (page by page, never full file in RAM)
    Each page:
      Has selectable text? → PyMuPDF extracts directly
      Image/scanned page?  → Tesseract OCR → text
      Table detected?      → rows converted to text
      Track: page_number, section_heading, font_size

  Step 1.2 — Metadata
    Title + authors from first page
    Store: filename, page_count, upload_date, doc_type

  Step 1.3 — Chunk (4 levels)
    Level 1: 1 summary chunk per document
    Level 2: 1 chunk per section
    Level 3: paragraph chunks — 512 tokens, 64 overlap  ← main unit
    Level 4: sentence chunks  ← for exact citations
    Each chunk stores: doc_id, page_no, level, section, text
    section = the heading the chunk falls under (carried over to the next pages)
```

---

### Phase 2: Storage — Embed & Index

```
Chunks from Phase 1
        │
        ▼
Embed (fastembed / ONNX — all-MiniLM-L6-v2)
  Batch: 256 chunks per forward pass
  Output: 384-dim float32 vector per chunk (no PyTorch — runs on a 2 GB VPS)
        │
        ├──────────────────────────────────┐
        ▼                                  ▼
FAISS Vector Store                BM25 Keyword Index
  Stores vectors                    Stores token frequencies
  HNSW ANN index                    For exact name/code search
  Sharded per project               Pickled per project
  Written to disk once per upload (atomic swap)
        │
        ▼
SQLite / PostgreSQL
  documents: doc_id, title, pages, project_id, upload_date
  chunks:    chunk_id, doc_id, page_no, level, section, text, faiss_idx
  (chunk text needed to show citations and pass to LLM)
```

**How the three stores stay consistent** (the API and the Celery worker are separate
processes, each with its own in-memory copy of the indexes):

- **One writer at a time per project.** Index writes happen inside a Redis lock
  (`documind:index-lock:<project_id>`, auto-expires after 15 minutes if a worker dies).
  Embedding runs *outside* the lock, so slow work never blocks other uploads.
- **Atomic files.** Indexes are written to a temp file and swapped in with `os.replace`,
  so a reader never sees a half-written file.
- **Change detection.** Every process compares a file signature (modified time, size and
  inode) before using its in-memory copy, and reloads when another process changed it.
  If the files were deleted, the stale copy is dropped instead of being served.
- **Fast delete.** Deleting a document keeps the stored vectors of the remaining chunks and
  rebuilds from them (`retain()`); nothing is re-embedded. It takes about 0.3 s.
- **Safe upload task.** A re-delivered task for an already-indexed document is skipped, and if
  the document is deleted while it is still being processed, the result is discarded.

---

### Phase 3: Retrieval — Hybrid Search

```
User Question
        │
        ▼
Embed question → 384-dim vector
        │
        ├──────────────────────────────────┐
        ▼                                  ▼
FAISS top-30 by cosine similarity    BM25 top-30 by keyword score
        │                                  │
        └──────────────┬───────────────────┘
                       ▼
        Reciprocal Rank Fusion (k = 60) → combined list
                       │
                       ▼
        Take the best 40, fetch their text from SQLite
                       │
                       ▼
        Drop contents pages and bibliographies (chunk_filter.py)
        Keep up to 25 candidates
                       │
                       ▼
        Cross-encoder re-ranking → top-10 per sub-question
                       │
                       ▼
        Merge sub-questions, de-duplicate → top-6 chunks overall
        Attach: doc_title, page_no, section, chunk_id
```

The filter in [chunk_filter.py](app/retrieval/chunk_filter.py) flags table-of-contents pages
(many numbered headings or dot leaders), pages that open with "References" or "Bibliography",
and text that is mostly citations (dense with years and publication markers). If fewer than
3 chunks survive, the unfiltered list is used instead, so a question is never left without evidence.

---

### Phase 4: Reasoning — LangGraph

```
LangGraph StateGraph
─────────────────────────────────────────────────────

  START → decompose  (a follow-up like "say that more simply?" is first rewritten into a
                      standalone question using the chat history; then a complex question
                      is split into 2-4 sub-questions; simple ones skip the LLM entirely)
        → retrieve   (parallel, one thread per sub-question)
        → aggregate  (numbers the evidence [1] [2] [3] ...)
        → reason     (GROQ LLM writes the answer, citing [n])
        → format     (citation cards, exact quotes, follow-up questions)
        → END
```

The graph is linear: it runs once per question and does not loop back.

**Confidence** is not the model's self-rating. It is the average of the top-3 reranker
scores, clamped and mapped to 5%-99%. It tells you how well the evidence matched the
question, not whether the answer is correct.

---

### Phase 5: Response — Stream to UI

```
GROQ writes the answer → FastAPI forwards each piece as SSE the moment it arrives → Streamlit
paints it into the chat bubble as it grows. Status events ("Searching…", "Reading the
evidence…", "Adding sources…") fill the quiet moments.
When the answer has finished:
  citations    → st.expander() per source
  confidence   → st.progress()
  follow_ups   → st.button() per suggestion
  audit entry  → written to DB silently (stores the real chunk_ids used)
```

> The streaming is real. `/query` runs retrieval first (decompose → retrieve → aggregate,
> about 2–3 s), then forwards GROQ's tokens as they are written. Sources, exact quotes,
> confidence and follow-ups need the finished answer, so they arrive in a final `metadata`
> event after the text. If the model fails mid-answer, the UI replaces the partial text with
> an error and nothing is saved to memory or the audit log; only a complete answer is.
> Events: `status` (searching / reasoning / sources), `token`, `metadata`, then `[DONE]`.
> `/query` and `/upload` are ordinary `def` routes, so FastAPI runs them in worker threads
> and a slow question does not block `/health` or other requests.

---

### Phase 6: Unique Feature Pipelines

All 5 unique features run as **separate LangGraph pipelines** triggered after indexing:

```
After all PDFs indexed:
        │
        ├─ LangGraph: Contradiction Pipeline
        │    Match same-topic passages across each pair of docs
        │    GROQ judge → verbatim-quote check → skeptical reviewer (3 votes)
        │    Store results (with page numbers) → contradictions table
        │    Record how many comparisons ran → contradiction_scans table
        │    Available via GET /contradictions and GET /contradictions/status
        │
        ├─ LangGraph: Knowledge Gap Pipeline
        │    Extract all topics covered (Level 1 + 2 chunks)
        │    GROQ: "What important topics are missing?"
        │    Store results → gaps table in DB
        │    Available via GET /gaps
        │
        ├─ LangGraph: Smart Questions Pipeline
        │    Sample representative chunks from all docs
        │    GROQ: "Generate 10 high-value questions for this doc set"
        │    Store results → questions table in DB
        │    Available via GET /questions
        │    Shown in Streamlit when chat is empty
        │
        ├─ LangGraph: Insights Pipeline
        │    Extract claims → find patterns → find anomalies → find trends
        │    Store results → insights table in DB
        │    Available via GET /insights
        │    Shown on project dashboard load
        │
        └─ Timeline Pipeline (on-demand)
             User clicks "Build Timeline"
             Year per document detected from its own text (doc_year.py)
             ~8 passages sampled across the whole document (doc_sampling.py)
             GROQ extracts the key claims, each cited to a page; events sorted by year
             Available via POST /timeline?project_id=...
```

---

## Scalability Design

| Challenge | Solution |
|---|---|
| 1000+ page PDF | PyMuPDF streams one page at a time — RAM never spikes |
| Any number of PDFs | FAISS sharded per project — unused shards stay on disk |
| Slow embedding | Celery workers batch 256 chunks — add workers to scale |
| Slow PDF parsing | Each of 4 threads opens the file once and takes an interleaved share of the pages (opening it once per page cost 0.7 s each on a 487-page book). Table detection is skipped on pages with no ruled lines |
| Several uploads at once | One Redis lock per project serialises only the short index write; embedding runs in parallel |
| Delete a document | Rebuilt from stored vectors, no re-embedding (about 0.3 s) |
| Repeated questions | Redis cache 1-hour TTL — skips LLM entirely |
| Unique feature pipelines | Run as background Celery jobs after indexing — non-blocking |
| Contradiction scan | Only runs once per upload batch, results cached in DB |
| Many concurrent users | Blocking routes run in FastAPI's thread pool, so `/health` stays fast during a slow query; heavy work goes to the Celery queue |
| FAISS gets large | Switch to IndexIVFFlat (nlist=1024) for sublinear search |
| Cheap VPS (2 GB RAM) | Embeddings + reranking use **fastembed (ONNX runtime)** instead of PyTorch — the whole stack fits a 2 GB / 2 vCPU droplet |

---

### Deployment footprint

The LLM runs remotely on GROQ, and the local ML models use the **ONNX runtime** (via `fastembed`) rather than PyTorch. This keeps the resident memory small:

| Tier | Droplet | Notes |
|---|---|---|
| Minimum | **2 vCPU / 2 GB** (+ 2 GB swap) | Works after the PyTorch→ONNX change; add swap for the build/first model download |
| Comfortable | 2 vCPU / 4 GB | Smooth for small multi-user use |
| Headroom | 4 vCPU / 8 GB | Larger PDFs + more concurrency |

> On a fresh VPS, re-upload your PDFs after deploying — ONNX vectors are not bit-identical to the old PyTorch ones, so the FAISS index should be rebuilt (the dimension is unchanged at 384).

---

## Reliability & Concurrency

The FastAPI process and the Celery worker are separate programs. Each keeps its own
in-memory copy of the FAISS and BM25 indexes, so they have to agree about what is on disk.

| Problem | What the code does |
|---|---|
| Worker still serves a deleted document | Each process checks a file signature (modified time, size, inode) before using its copy. If the files changed, it reloads. If they were deleted, it drops the copy. |
| Two uploads overwrite each other's index | Index writes run inside a per-project Redis lock (`app/storage/locks.py`). Embedding happens outside the lock, so only the short write is serialised. |
| A crash leaves a half-written index | Files are written to a temp name and swapped in with `os.replace`. A reader that sees the index and ID map disagree retries until they match. |
| Delete re-embeds the whole project | `retain()` keeps the stored vectors of the remaining chunks and rebuilds from them. About 0.3 s, no embedding. One shared function (`index_rebuild.py`) replaces three copies of the old rebuild code. |
| The same task is delivered twice | The ingest task skips a document that is already `indexed`. |
| A document is deleted while still being processed | Inside the lock the task checks the document still exists. If not, it returns `cancelled` and writes nothing. |
| A slow question blocks everything | `/query` and `/upload` are plain `def` routes, so FastAPI runs them in its thread pool. `/health` stayed at about 8 ms during a 22 s question. |
| The audit log could not prove which evidence was used | Each citation carries its real `chunk_id`, and the audit log stores those ids instead of the numbers 1, 2, 3. |

**Upload speed.** The parser used to open the PDF again for every page, which cost about
0.7 s each on a 487-page book. Now each of 4 threads opens the file once and takes an
interleaved share of the pages. Table detection is skipped on pages that have no drawn lines.
Measured on a 7.8 MB, 487-page book: parsing went from roughly 345-470 s to 107 s, and a
full upload from about 458 s to 147 s.

**Instant answers for repeated questions.** When the same question is asked again about the
same documents, the saved answer comes back in about a third of a second, with no search and no
AI request, so it does not use the daily limit (`app/memory/answer_cache.py`, kept in Redis for
`ANSWER_CACHE_DAYS`, 7). Measured: *"What does the chart on page 5 show?"* took 5.0 s the first
time and 0.3 s the second, with the same answer and sources. To stay correct, a saved answer is
used only when:

| Rule | Why |
|---|---|
| The question stands on its own (`needs_context` is false) | "Why?" or "explain that more simply" means something different in every conversation |
| The same PDFs are ticked in "Use these PDFs" | A different selection has different evidence |
| The documents have not changed | The key holds a fingerprint of every stored passage of those documents, so an upload, a delete or charts read again give a new key |
| It was a good answer | Sources, at least 50% confidence and the answer check did not find it unsupported; errors and "not in your documents" answers are never kept |

**The same question in other words counts too.** A question is compared by its *signature*: the
words that only shape the wording ("what is", "explain", "tell me about", "please", "does … show")
are dropped, a plural becomes singular, and every other word must match **in the same order**.
So *"Explain LPCMCI"*, *"What is LPCMCI?"* and *"Tell me about LPCMCI"* share one saved answer
(measured: *"Explain slide 10 of the LPCMCI slides"* 6.2 s, then *"What is slide 10 of the LPCMCI
slides about?"* 0.3 s, the same answer). It is strict on purpose, so a different question never
gets a wrong answer:

| Stay different | Because |
|---|---|
| "advantages" / "disadvantages" | different words |
| "Does A cause B?" / "Does B cause A?" | different order |
| "How does it work?" / "Why does it work?" | how, why, when, where, who and which count |
| "slide 10" / "slide 11" | numbers count |
| "briefly" / "in detail", "not covered" / "covered", "and" / "or" | these words count |

A question made only of wording words is compared as written. A saved answer still goes into the chat history and the follow-up memory, and the audit
log records it as "saved answer". Under it the chat shows *"⚡ Instant answer…"* and a **↻ Fresh
answer** button that asks the AI again and keeps the new answer instead. `ANSWER_CACHE=false`
turns it off; if Redis cannot be reached the question is simply answered normally.

---

## Accuracy Safeguards

- **Citations skip junk.** Contents pages and bibliographies are filtered out before the
  re-ranker, so they cannot take an evidence slot or show up as a source.
- **Contradictions are strict.** Two passages are only compared when they are about the same
  question. The judge must be able to say each document holds that position itself (not as
  history or as a view it criticises), and the two must be impossible to both be true.
  Quotes must appear word-for-word in the source, and a second reviewer (who reads the full
  passages and votes up to 3 times) has to agree.
  Control tests: a made-up pair with opposite findings was found, and a history-of-science
  passage that only looked like a conflict was rejected. A real pair of documents that agree
  returns zero contradictions, which is a correct result, not an error.
- **Confidence is evidence strength.** It comes from the re-ranker scores, not from the
  model. It says how well the retrieved text matched the question. It is not a guarantee
  that the answer is right. The contradiction cards show the judge's own rating, which is
  only a rough guide.
- **Keyword search ignores punctuation.** The tokenizer lower-cases, normalises PDF ligatures,
  drops punctuation and possessives, and keeps compound terms whole *and* split ("d-separation"
  matches "d-separation" and "separation"; "ICD-10" and "18.5" stay exact). The old whitespace
  tokenizer missed 13-30% of the chunks containing an ordinary word, and 87% for "(DAG)", because
  "FDA," and "(DAG)" were different tokens from "FDA" and "DAG". An index built with the old
  tokenizer is detected by a version stamp and re-tokenised from the stored chunk text at
  startup (no re-embedding, well under a second).
- **Words split by a PDF line break are joined back.** "con- troversy" (a word hyphenated
  across two lines) is indexed as "controversy" as well, so a keyword search for the whole word
  finds it (4 more passages in the Pearl book for "controversy"). The hyphenated form is kept
  too, for real compounds ("well- known"); "pre- and post-test" and "d-separation" are left alone.
- **The contradiction scan looks wider before it asks the AI.** It matches up to 40 passages
  per document pair with the local models, then sends the 8 best-matched pairs to the AI judge.
  Before, it sent the first 8 evenly-spaced passages, several of which had no counterpart and
  were wasted. The counterpart search is restricted to the other document, so a large book can
  no longer crowd a small document out of the results.
- **Timeline years come from the document, not the model.** `app/reasoning/doc_year.py` reads
  the copyright and publication notices (`© Judea Pearl 2000, 2009`, `Second edition 2009`),
  dated first-page lines and the file name, and ignores years that are not the publication year:
  reprints ("8th printing 2008"), third-party credits ("Copyright 1995, with permission from
  ...") and awards ("Lakatos Award for 2001"). The PDF's own creation date is only a flagged last
  resort, since it is often the scan date (this book's says 2013). Nothing is guessed from the
  upload date: no evidence means "Undated". The model only writes the claims.
- **The UI escapes everything.** Text from PDFs and from the model is HTML-escaped before it
  is placed in the page. `[1]`, `[2]` markers stay in the answer as small superscripts that
  match the numbered source cards.
- **Answers render cleanly.** The model writes markdown and LaTeX, which used to show as raw
  `*asterisks*` and `\(a \perp b\)`. `frontend/formatting.py` renders bold, italics, headings,
  nested bullet and numbered lists, and converts formulas to readable text (`a ⫫ b ∣ S`,
  `i → m ← j`, subscripts). Formulas written with dollar signs (`$X^{1}$`, `$t-2$`, `$$...$$`,
  the style the image model uses) render too. Money such as "$5 and $10" is left alone: text between
  dollars counts as math only if it looks like a formula. Anything left over, such as an unmatched `*`,
  is removed.
- **Download a chat.** Above an open chat, **⬇ Markdown** and **⬇ PDF** save the whole
  conversation: every question with its answer, confidence, the PDFs it was asked about and its
  numbered sources (file, page, chart or table). The PDF uses the same rendering as the chat
  bubble, so lists, tables and formulas look the same, on white paper; its fonts are cut down
  to the letters used, so a long chat stays small. Made in `frontend/chat_export.py`, in the
  browser's app, with no extra request to the backend.

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Frontend** | **Streamlit** | **Chat, Contradictions, Gaps, Timeline, Insights UI** |
| LLM | GROQ API (any model your key can use, e.g. `openai/gpt-oss-120b`) | Reasoning, contradiction detection, insight generation |
| Embeddings | fastembed (ONNX) — all-MiniLM-L6-v2 | Chunk + query vectorization — no PyTorch, low RAM |
| Orchestration | LangChain + LangGraph | All reasoning pipelines (Q&A + 5 unique features) |
| Vector Store | FAISS | ANN search over chunk embeddings |
| Sparse Search | BM25 (rank_bm25) | Keyword search for exact terms |
| Re-ranking | fastembed cross-encoder (ms-marco-MiniLM) | Precision re-ranking — no PyTorch |
| PDF Parsing | PyMuPDF (fitz) | Page-by-page text extraction |
| OCR | Tesseract (pytesseract) | Scanned page fallback (EasyOCR removed — it required PyTorch) |
| Backend | FastAPI | REST + SSE streaming |
| Task Queue | Celery + Redis | Background ingestion + feature pipelines |
| Database | SQLite (dev) / PostgreSQL (prod) | Chunks, docs, contradictions, gaps, insights |
| Cache | Redis | Query cache + session memory |
| HTTP Client | requests / httpx | Streamlit → FastAPI |

---

## Folder Structure

```
DocuMind/
│
├── frontend/
│   ├── app.py                        # the whole Streamlit UI (sidebar + 7 tabs; + Quality with ?dev=1)
│   ├── formatting.py                 # renders an answer as safe HTML (markdown + LaTeX)
│   ├── chat_export.py                # a chat as a Markdown file or a PDF (the download buttons)
│   └── api_client.py                 # every HTTP call to the backend, with timeouts
│
├── app/
│   ├── main.py                       # FastAPI app, routers, startup index sync
│   ├── config.py                     # settings loaded from .env
│   │
│   ├── api/routes/
│   │   ├── upload.py                 # POST /upload — PDF, Word, PowerPoint, Excel, CSV, text; skips identical files
│   │   ├── query.py                  # POST /query — SSE answer (optional doc_ids)
│   │   ├── documents.py              # GET /documents, DELETE /documents/{doc_id}
│   │   ├── jobs.py                   # GET /jobs/{job_id}
│   │   ├── contradictions.py         # GET /contradictions, POST /contradictions/run
│   │   ├── gaps.py                   # GET /gaps, POST /gaps/run
│   │   ├── questions.py              # GET /questions, POST /questions/run
│   │   ├── insights.py               # GET /insights, POST /insights/run
│   │   ├── timeline.py               # POST /timeline
│   │   ├── brief.py                  # POST /brief
│   │   ├── chats.py                  # GET /chats, GET /chats/{id}, DELETE /chats/{id}
│   │   ├── projects.py               # GET /projects (the sidebar's project dropdown)
│   │   └── evaluation.py             # /eval/... the quality check (questions, runs, reports)
│   │
│   ├── ingestion/
│   │   ├── pdf_parser.py             # PyMuPDF + OCR, one file handle per thread
│   │   ├── chunker.py                # levels 1-3 (level 4 implemented, not run) + table/figure chunks
│   │   ├── visuals.py                # tables -> Markdown, figures -> image-model description / OCR
│   │   ├── page_numbers.py           # printed page / slide numbers ("slide 10" is not PDF page 10)
│   │   ├── convert.py                # Word / PowerPoint / Excel / CSV / text -> PDF on upload
│   │   └── embedder.py               # fastembed / ONNX batch embedding
│   │
│   ├── storage/
│   │   ├── vector_store.py           # FAISS HNSW per project, atomic writes
│   │   ├── bm25_store.py             # BM25 per project, punctuation-aware tokenizer
│   │   ├── project_names.py          # safe project names (never a path outside data/indexes)
│   │   ├── file_hash.py              # SHA-256 fingerprint used to spot duplicate uploads
│   │   ├── index_rebuild.py          # one shared rebuild (re-uses stored vectors)
│   │   ├── locks.py                  # per-project Redis lock for index writers
│   │   ├── db.py                     # SQLAlchemy setup
│   │   └── models.py                 # Document, Chunk, Contradiction, KnowledgeGap,
│   │                                 # Insight, SmartQuestion, SourceGuide, AuditLog
│   ├── retrieval/
│   │   ├── hybrid_search.py          # FAISS + BM25 + RRF (can be limited to chosen chunks)
│   │   ├── scope.py                  # chosen documents -> the chunk ids a search may use
│   │   ├── reranker.py               # cross-encoder
│   │   ├── context_assembler.py      # chunk_id -> text + metadata from SQLite
│   │   ├── chunk_filter.py           # drops contents pages and bibliographies
│   │   └── page_view.py              # the PDF page as an image, cited sentence highlighted
│   │
│   ├── reasoning/
│   │   ├── llm.py                    # the AI model for every feature, with the backup model behind it
│   │   ├── ai_errors.py              # plain messages when the AI cannot answer
│   │   ├── qa_graph.py               # linear 5-node Q&A graph
│   │   ├── nodes/                    # decompose, retrieve, aggregate, reason, format
│   │   ├── contradiction_graph.py    # matched passages -> judge -> reviewer
│   │   ├── gap_graph.py              # knowledge gaps
│   │   ├── questions_graph.py        # smart questions
│   │   ├── insights_graph.py         # proactive insights
│   │   ├── timeline_graph.py         # evolution timeline
│   │   ├── doc_year.py               # finds a document's publication year from its own text
│   │   ├── doc_sampling.py           # picks passages from across a whole document for the timeline
│   │   └── state.py                  # shared typed state
│   │
│   ├── evaluation/
│   │   ├── golden_set.py             # test questions: create (AI, checked) / load / save
│   │   ├── metrics.py                # hit@k, MRR, fact matching, run-to-run change
│   │   ├── runner.py                 # run the check, keep the reports (also a command line)
│   │   ├── ragas_eval.py             # RAGAS scores with an AI judge (internal; also a command line)
│   │   └── alerts.py                 # "[QUALITY ALERT]" when a score drops by 10 points or more
│   │
│   ├── memory/
│   │   ├── session_manager.py        # Redis conversation history (an atomic list, no lost turns)
│   │   ├── chat_store.py             # permanent chat history in SQLite ("Past chats")
│   │   └── answer_cache.py           # instant answers for repeated questions (Redis)
│   │
│   └── workers/
│       ├── celery_app.py             # + the timetable of the automatic quality checks
│       └── tasks.py                  # ingest_pdf, read_visuals, quality check + gaps / contradictions / source guide
│
├── tests/
│   ├── test_project_names.py         # 8 tests: unsafe project names are refused everywhere
│   ├── test_scoped_features.py       # 8 tests: "Use these PDFs" in contradictions, gaps, questions, insights, timeline, brief
│   ├── test_projects.py              # 2 tests: the project list (counts, newest first)
│   ├── test_chat_history.py          # 20 tests: saving, reopening, continuing, deleting and searching chats
│   ├── test_answer_cache.py          # 22 tests: instant answers for the same standalone question (also in other words), PDFs and documents; good answers only; "Fresh answer"
│   ├── test_answer_check.py          # 28 tests: confidence = how well the PDFs back the answer
│   ├── test_doc_scope.py             # 29 tests: ask-about-chosen-documents, questions about a page, duplicate uploads
│   ├── test_scope_frontend.py        # 17 tests: duplicate notice, picker labels, confidence line, not-found warning, chat and project labels, citation style, name rule, requests
│   ├── test_index_reliability.py     # 18 tests: index consistency + keyword tokenizer
│   ├── test_answer_format.py         # 52 tests: how answers are rendered in the chat (lists, tables, maths)
│   ├── test_doc_year.py              # 17 tests: how a document's year is detected
│   ├── test_streaming.py             # 7 tests: the live /query stream (order, errors, saving)
│   ├── test_stream_client.py         # 6 tests: the frontend's stream reader
│   ├── test_doc_sampling.py          # 13 tests: which passages the timeline reads
│   ├── test_session_memory.py        # 12 tests: chat history in Redis (concurrent turns, window, TTL)
│   ├── test_followup.py              # 23 tests: rewriting follow-up questions for search
│   ├── test_contradiction_reliability.py  # 52 tests: rate limits, shortlist, reviewer vote, safe saving, status
│   ├── test_page_view.py             # 18 tests: finding and highlighting the cited sentence, the page-image endpoints
│   ├── test_visuals.py               # 41 tests: tables -> Markdown, finding figures, image model / OCR fallback, reading again keeps good descriptions, daily-limit notice, "Try again" only when stuck, nightly fixing of weak charts
│   ├── test_evaluation.py            # 18 tests: scoring, creating questions, runs, limits, endpoints
│   ├── test_quality_frontend.py      # 10 tests: page-view captions, badges, the report table, requests
│   ├── test_ragas_eval.py            # 18 tests: RAGAS scores, picking questions, alerts (complete runs only), cleaned answers, timetable, endpoints
│   ├── test_llm_backup.py            # 28 tests: when the backup model answers, and when it must not; the other provider behind both GROQ models
│   ├── test_convert.py               # 36 tests: Word / PowerPoint / Excel / CSV / text to PDF, slide = page, upload reasons, short slides searchable
│   ├── test_page_numbers.py          # 17 tests: printed page / slide numbers (labels, margins), page-only questions, "slide 10" finds it, upgrade of older uploads
│   ├── test_section_headings.py      # 14 tests: what is a heading, section labels stop after 4 pages, carried to the next page, upgrade of older uploads (headings, short pages), search finds a continued list
│   ├── test_ai_errors.py             # 16 tests: clear messages when the AI's limit is used up, saved results kept
│   ├── test_ai_error_client.py       # 6 tests: the UI keeps and shows why an AI feature failed
│   └── test_chat_export.py           # 13 tests: downloading a chat as Markdown or PDF
│
├── data/
│   ├── uploads/                      # raw PDFs
│   ├── indexes/                      # FAISS + BM25 per project
│   ├── db/                           # SQLite (dev)
│   └── eval/<project>/               # quality checks: golden_set.json + reports/ + ragas/ (not in git)
│
├── .github/workflows/tests.yml       # CI: every test on each push (GitHub Actions, no API key needed)
├── Dockerfile.backend / Dockerfile.celery / Dockerfile.frontend
├── docker-compose.yml
├── start.bat                         # Windows: launches backend, worker (+ scheduled checks), frontend
├── requirements.txt
├── .env.example
└── README.md
```

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/upload` | Upload PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), CSV or text (.txt, .md) files, any count. Non-PDFs are turned into a PDF. A file identical to one already in the project is skipped and listed under `duplicates`; an unusable one is listed under `rejected` with the reason in `rejected_why` |
| GET | `/jobs/{job_id}` | Upload + indexing progress |
| POST | `/query` | Ask a question (streaming SSE). Optional `doc_ids` limits the search to those documents |
| GET | `/documents` | List indexed PDFs in a project |
| DELETE | `/documents/{doc_id}` | Remove a PDF (fast: no re-embedding) |
| GET | `/contradictions` | Get detected contradictions (results of deleted documents are never shown). Optional `doc_ids`: only pairs among those documents |
| GET | `/contradictions/status` | What the last scan managed to do: how many comparisons ran, how many failed, and why |
| GET | `/gaps` | Get knowledge gaps |
| GET | `/questions` | Get smart questions for doc set |
| POST | `/timeline` | Build the evolution timeline for a topic |
| GET | `/insights` | Get proactive insights |
| POST | `/contradictions/run`, `/gaps/run`, `/questions/run`, `/insights/run` | Recompute that feature now (otherwise the cached result is returned) |
| POST | `/brief` | 3-sentence summary of the whole collection |
| GET | `/chats?project_id=` | Saved chats of a project, most recent first. With `&q=words`: only the chats containing every word, each with the matching part (`match`) |
| GET | `/chats/{session_id}` | One saved chat with its answers, sources and confidence |
| DELETE | `/chats/{session_id}` | Delete a saved chat |
| GET | `/projects` | Every project with documents or chats, with counts, most recently used first |
| GET | `/chunks/{chunk_id}/page-image?quote=` | The page a citation comes from as a PNG, the quote highlighted (a table/figure outlined) |
| GET | `/documents/{doc_id}/page-image?page=&quote=` | Any page as a PNG with `quote` highlighted (used by contradiction cards) |
| POST | `/documents/{doc_id}/visuals` | Read the tables & figures of an older upload in the background (`redo=true`: read again, improving only weak chart descriptions) |
| GET | `/eval/questions`, `/eval/report` | The project's test questions; the newest quality report (+ the previous one's scores) |
| POST | `/eval/questions`, `/eval/run?answers=` | Create test questions (AI); run the quality check (search only is free) |
| GET / POST | `/eval/ragas`, `/eval/ragas/run?limit=` | Internal: the newest RAGAS report; run the RAGAS check (background job) |
| GET | `/health` | Liveness check (`{"status": "ok"}`) |

Conversation history is kept in Redis per `session_id`, and every answer is written to the `audit_logs` table. Neither has its own endpoint.

---

## Setup & Run

---

### Option A — Run Locally (Recommended for Development)

#### Prerequisites

| Requirement | Version | Install |
|---|---|---|
| Python | 3.10+ | [python.org](https://python.org) |
| Redis | 7+ | See below |
| Tesseract OCR | any | See below |
| GROQ API Key | — | [console.groq.com](https://console.groq.com) (free) |

**Install Redis:**
```bash
# Windows (using WSL or Chocolatey)
choco install redis-64
# OR use the Windows Redis port: https://github.com/microsoftarchive/redis/releases

# macOS
brew install redis

# Linux (Ubuntu/Debian)
sudo apt-get install redis-server
```

**Install Tesseract (for scanned PDFs):**
```bash
# Windows — download installer from:
# https://github.com/UB-Mannheim/tesseract/wiki
# Add to PATH after install

# macOS
brew install tesseract

# Linux
sudo apt-get install tesseract-ocr
```

---

#### Step 1 — Clone & Create Virtual Environment
```bash
cd Desktop
# The project folder already exists at Multiple_Pdf_Upload_RAG
cd Multiple_Pdf_Upload_RAG

# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate
```

#### Step 2 — Install Dependencies
```bash
pip install -r requirements.txt
```
> This installs: FastAPI, LangChain, LangGraph, GROQ, fastembed (ONNX runtime — no PyTorch), FAISS, BM25, Celery, Redis, Streamlit, PyMuPDF, SQLAlchemy, and all other dependencies.

#### Step 3 — Configure Environment
Open the `.env` file and make sure it has your GROQ API key:
```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
# Backup model: answers when the main one is out of daily requests, busy or down (empty = none)
GROQ_BACKUP_MODEL=openai/gpt-oss-20b
# Optional last resort at another AI provider (OpenAI-compatible; empty key = off)
OTHER_PROVIDER_URL=https://api.cerebras.ai/v1
OTHER_PROVIDER_KEY=
OTHER_PROVIDER_MODEL=gpt-oss-120b
REDIS_URL=redis://localhost:6379
DATABASE_URL=sqlite:///./data/db/documind.db
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
CHUNK_SIZE=512
CHUNK_OVERLAP=64
MAX_CHUNKS_RETRIEVED=20
UPLOAD_DIR=data/uploads
INDEX_DIR=data/indexes
DB_DIR=data/db
# Tables & charts (optional): the image-reading model, empty = OCR only
VISION_MODEL=qwen/qwen3.8-27b
MAX_VISION_FIGURES=30
# Internal quality checks: the RAGAS judge, questions per RAGAS run, automatic runs on/off
RAGAS_JUDGE_MODEL=openai/gpt-oss-20b
RAGAS_QUESTIONS=5
AUTO_QUALITY_CHECKS=true
```

> **Pick a model your key can use.** GROQ retires models over time. `llama3-70b-8192` and
> `llama-3.3-70b-versatile` both returned `404 model_not_found` on one key, and every AI step
> (answers, summaries, gaps, contradictions, insights) failed while upload and search still
> worked. List what your key can see with
> `curl -s https://api.groq.com/openai/v1/models -H "Authorization: Bearer $GROQ_API_KEY"`
> and set `GROQ_MODEL` to one of them. The default in `app/config.py` is only a fallback.

> **The backup model keeps the app working.** Every AI feature goes through one helper
> (`app/reasoning/llm.py`). When the main model has used up its daily requests, is still busy
> after the client's own waits, cannot be reached, or no longer exists, the same request goes to
> `GROQ_BACKUP_MODEL`. GROQ counts limits per model, so the backup has its own 100 requests a
> day: roughly twice as many questions a day before the app stops. It never switches in the
> middle of a streamed answer, and never for a refused API key. The sidebar shows
> "⚠️ Using the backup AI model" for 20 minutes after a switch (`GET /ai/status`), also when
> the switch happened in the worker (scans, gaps, source guides): it is shared through Redis
> (`llm:backup_switch`). The
> contradiction scan waits out per-minute limits itself, so only a daily limit or an outage
> switches it. Checked live: with the main model set to a name that does not exist, the
> backup answered.
>
> **A backup at another provider, for when GROQ itself is down.** Behind both GROQ models sits
> a last resort at a different company (`OTHER_PROVIDER_URL`, `OTHER_PROVIDER_KEY`,
> `OTHER_PROVIDER_MODEL`): any OpenAI-compatible service (Cerebras, OpenRouter, Together, ...).
> The order is main → GROQ backup → other provider, each step by the same rules; if all three
> fail, the main model's error is shown. It is **off until you set `OTHER_PROVIDER_KEY`** (make a
> free key at the provider, put it in `.env`, then `docker compose up -d --force-recreate backend
> worker`). The sidebar then says *"GROQ's AI models cannot answer right now, so another AI
> provider answers: ..."*. Checked live by pointing it at GROQ's own OpenAI-compatible address with
> both GROQ models set to names that do not exist: the third model answered, plain and streamed.

#### Step 4 — Create Data Directories
```bash
# Windows
mkdir data\uploads data\indexes data\db

# macOS / Linux
mkdir -p data/uploads data/indexes data/db
```

#### Step 5 — Start All 4 Services (4 separate terminals)

Open **4 terminal windows** in the project folder, run one command in each:

**Terminal 1 — Redis (message broker)**
```bash
redis-server
```
You should see: `Ready to accept connections`

**Terminal 2 — FastAPI Backend (port 8000)**
```bash
# Make sure venv is activated
uvicorn app.main:app --reload --port 8000
```
You should see: `Uvicorn running on http://127.0.0.1:8000`

**Terminal 3 — Celery Worker (PDF background processing)**
```bash
# Make sure venv is activated
celery -A app.workers.celery_app worker --loglevel=info --pool=threads --concurrency=4
```
You should see: `celery@... ready`

**Terminal 4 — Streamlit Frontend (port 8501)**
```bash
# Make sure venv is activated
streamlit run frontend/app.py --server.port 8501
```
You should see: `You can now view your Streamlit app in your browser`

#### Step 6 — Open in Browser
```
http://localhost:8501
```

---

### Option B — Run with Docker (One Command)

#### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running

#### Run
```bash
# Build and start all 4 services (Redis, FastAPI, Celery, Streamlit)
docker compose up --build
```

Your `.env` (with the GROQ key) is **not** copied into the images: `.dockerignore` keeps it out,
and `docker-compose.yml` passes it to the containers when they start (`env_file`). So an image
can be shared without the key. After changing `.env`, run
`docker compose up -d --force-recreate backend worker frontend`.

First run downloads models (~500 MB) — takes 3-5 minutes.

#### Open in Browser
```
http://localhost:8501
```

#### Stop
```bash
docker compose down
```

#### Stop and delete all data
```bash
docker compose down -v
```

---

### Verify Everything Is Working

After starting, check these URLs in your browser:

| URL | Expected Result |
|---|---|
| `http://localhost:8000/health` | `{"status": "ok"}` |
| `http://localhost:8000/docs` | FastAPI Swagger UI (all endpoints listed) |
| `http://localhost:8501` | DocuMind Streamlit app |

The sidebar should show **● API Online** (green) — if it shows **● API Offline** (red), the FastAPI backend is not running.

---

### Quick Test (Verify the Full Pipeline Works)

1. Open `http://localhost:8501`
2. In the sidebar — **Project ID**: type `test-project`
3. Upload any PDF file using the file uploader
4. Watch the progress bar go 0% → 100% (takes 5-30s depending on PDF size)
5. Once indexed (green checkmark), type a question in the chat
6. You should get a streamed answer with citations (page numbers + text snippets)
7. Click **⚡ Contradictions** tab → **🔄 Re-scan Contradictions**. This needs **at least 2
   different PDFs** (different file names). With one PDF the tab says so. Zero results is a
   valid answer when the documents agree.
8. Click **💡 Smart Questions** tab → **Generate Smart Questions**

> Click **⬆ Upload & Index** once per batch. The file box empties itself after a successful
> upload, so the same files cannot be sent twice.

---

### Troubleshooting

| Problem | Fix |
|---|---|
| `API Offline` in sidebar | Start FastAPI: `uvicorn app.main:app --reload --port 8000` |
| `redis.exceptions.ConnectionError` | Start Redis: `redis-server` |
| PDF stuck at 0% | Check Celery terminal — worker must be running |
| `ModuleNotFoundError` | Activate venv and run `pip install -r requirements.txt` |
| Tesseract not found | Install Tesseract and add to system PATH |
| Port 8000 already in use | `uvicorn app.main:app --reload --port 8001` and update `BACKEND_URL` in `.env` |
| SQLite database error | Run `mkdir -p data/db` to create the directory |
| Answers, gaps or summaries fail with `404 model_not_found` | The `GROQ_MODEL` in `.env` was retired. Pick a current one (see the note under Step 3) and restart the backend and worker |
| Everything that uses the model fails with `429 rate_limit_exceeded` ("requests per day") | The GROQ daily request caps of both the main and the backup model are used up. They refill gradually (about one request per 14 minutes at 100 a day), so wait, use a higher tier or other models in `GROQ_MODEL` / `GROQ_BACKUP_MODEL`, or set `OTHER_PROVIDER_KEY` so another provider answers |
| The backend takes 2-3 minutes to start after a rebuild and Docker calls it `unhealthy` | The search models were downloaded again. `FASTEMBED_CACHE_PATH=/root/.cache/fastembed` (set in `docker-compose.yml`) keeps them in the `model_cache` volume; the first start after this change still downloads them once |
| A large PDF takes minutes to index | A 487-page book takes about 2.5 minutes. Check progress with `docker compose logs worker`. Do not click Upload again: that queues a duplicate |
| Red icon on a file in the uploader | The page was open from before a restart. Hard-refresh (Ctrl+Shift+R) and add the file again |

---

## Running the Tests

`tests/test_index_reliability.py` covers the index consistency work (concurrent adds, stale
copies after a delete, atomic writes, the cross-process lock, rebuilding without
re-embedding) and the keyword tokenizer (punctuation, compound terms, and the upgrade of an
old index). It needs Redis reachable (the lock uses it), so run it inside the backend
container. The `tests/` folder is not copied into the image and pytest is not installed, so
the file is piped in and runs with the standard `unittest` runner:

```bash
docker compose exec -T backend python -W ignore - < tests/test_index_reliability.py
```

Expected ending: `Ran 18 tests` and `OK`.

The streaming endpoint has its own 7 tests (event order, mid-answer failures, what gets
saved). They use fake model output, so no GROQ call is made, but they import the backend, so
run them in the container too. The chat-history tests (12) need Redis, so they run there as
well; they fire 40 turns at one session at once and check none is lost. The follow-up tests
(23) and the contradiction reliability tests (52) use a fake model, so they cost no GROQ requests:

```bash
docker compose exec -T backend python -W ignore - < tests/test_streaming.py
docker compose exec -T backend python -W ignore - < tests/test_session_memory.py
docker compose exec -T backend python -W ignore - < tests/test_chat_history.py
docker compose exec -T backend python -W ignore - < tests/test_projects.py
docker compose exec -T backend python -W ignore - < tests/test_scoped_features.py
docker compose exec -T backend python -W ignore - < tests/test_project_names.py
docker compose exec -T backend python -W ignore - < tests/test_followup.py
docker compose exec -T backend python -W ignore - < tests/test_contradiction_reliability.py
docker compose exec -T backend python -W ignore - < tests/test_doc_scope.py
docker compose exec -T backend python -W ignore - < tests/test_answer_check.py
docker compose exec -T backend python -W ignore - < tests/test_page_view.py
docker compose exec -T backend python -W ignore - < tests/test_visuals.py
docker compose exec -T backend python -W ignore - < tests/test_evaluation.py
docker compose exec -T backend python -W ignore - < tests/test_ai_errors.py
docker compose exec -T backend python -W ignore - < tests/test_ragas_eval.py
docker compose exec -T backend python -W ignore - < tests/test_llm_backup.py
docker compose exec -T backend python -W ignore - < tests/test_section_headings.py
docker compose exec -T backend python -W ignore - < tests/test_page_numbers.py
docker compose exec -T backend python -W ignore - < tests/test_convert.py
docker compose exec -T backend python -W ignore - < tests/test_answer_cache.py
```

The page-view (18), tables & figures (30), quality-check (18) and RAGAS (18) tests build their own small
PDFs and use a fake image model and fake answers, so they cost no AI requests.

The answer renderer (40 tests), the stream reader (6), the year detector (17), the
timeline sampler (13), the picker/duplicate/confidence/chat/project helpers (16) and the
page-view / quality-report helpers (10) need nothing but Python, so run them from the project folder:

```bash
python -m unittest tests.test_answer_format tests.test_stream_client tests.test_doc_year tests.test_doc_sampling tests.test_scope_frontend tests.test_quality_frontend tests.test_ai_error_client tests.test_chat_export -v
```

### Continuous integration (GitHub Actions)

`.github/workflows/tests.yml` runs every test above on each push to `master` and on every pull
request: Python 3.11, Tesseract, and a Redis service, the same as the containers. Every AI call
in the tests is faked, so it needs no API key or secret (a placeholder key is set). The search
models are cached between runs. The result is the **Tests** badge at the top of this README and
the ✅ / ❌ next to each commit on GitHub. It can also be started by hand from the Actions tab.

---

## Known Limitations

- **Reading figures is slow on the free tier.** The image model takes about 3-4 pictures a
  minute, so a paper with 30 figures needs several minutes (in the background; the text is
  searchable at once). Over its daily cap, figures are read with OCR, which gets the labels and
  numbers but not the meaning of a chart. Use **✨ Describe them properly** later for a full
  description (only those charts are read again).
- **Only ruled tables are found as tables.** A table drawn without lines (common on slides) is
  not detected as one, but a slide is described by the image model, which reads it.
- **Generated test questions are easy for search.** They are written from a passage and
  reuse its words. Add real, differently-worded questions to `golden_set.json` for a harder test.
- **Highlighting needs a text layer.** On a scanned page the page is shown without a highlight.
- **RAGAS answer relevancy reads low.** It asks the judge to turn the answer back into a
  question and compares that with the real question using the app's small local embedding
  model (MiniLM), which rates differently-worded questions as fairly far apart (a near-perfect
  rewording scores 0.89, an unrelated question 0.05). Two things make it fairer: the answer is
  judged without citation marks like [1] and Markdown, and the judge makes 3 guesses instead of
  one. A correct answer ("marginalizing over B") went from 0.39 to about 0.50 in tests, while an
  off-topic answer stays near 0.06. Larger embedding models (BGE) were tried and told right
  from wrong answers apart less well, so MiniLM is kept. Watch the change from week to week,
  not the exact value. The other three RAGAS scores are marked by the AI judge directly.
- **RAGAS needs real test questions.** A project whose test questions were created while the
  AI's daily limit was used up may hold only the 2 "not in the PDFs" questions; RAGAS then has
  nothing to score. Recreate them in the Quality tab (`?dev=1`) or with `--generate`.
- **The automatic checks spend AI requests on Sundays.** The weekly RAGAS run uses about 20
  main-model and 60 judge requests (5 questions). Set `RAGAS_QUESTIONS` lower, or
  `AUTO_QUALITY_CHECKS=false` to turn every automatic check off.

- **Project names are restricted.** They become folder names, so the API accepts only 1-64
  letters, digits, `-` and `_`, starting with a letter or digit. Anything else (for example
  `../x`) is refused with HTTP 400 (422 for `/query`), and the index stores check again before
  building a path.
- **A project exists through what it holds.** The project dropdown lists projects that have a PDF
  or a saved chat. A new, empty project disappears from the list once you switch away from it
  (nothing is lost, it had nothing in it). Typed project names are limited to letters, digits,
  `-` and `_`.

- **Chat history starts with this version.** Every finished answer is saved under "Past chats"
  (per project) and the open chat is kept in the address bar (`?chat=...`), so a refresh reopens
  it. Conversations from before this version, and answers that failed, are not saved.
  **🔍 Search past chats** above the list finds the chats that contain every word typed (in the
  title, a question or an answer, any case) and shows the matching part under each
  (`GET /chats?project_id=...&q=...`).

- **Duplicate detection is exact.** Only a byte-identical file is recognised (any file name). The
  same document re-exported or re-saved gives different bytes and is treated as new. Copies that
  were uploaded before this feature are fingerprinted at startup, but are not removed: delete the
  extra one with the 🗑 button. Identical copies are never compared with each other for
  contradictions.
- **"Use these PDFs" is a filter, not a hint.** The picker above the tabs applies to the Chat,
  Contradictions, Knowledge Gaps, Smart Questions, Insights, Timeline and the Collection Brief.
  With PDFs ticked, a question they cannot answer gets a weak answer instead of one from another
  file. Untick everything (or tick all) to use the whole project again. The contradiction scan
  always compares every pair of PDFs; the tab then shows only the pairs among the chosen ones.
  Gaps, questions and insights made for chosen PDFs are shown but not saved, so the project's
  saved all-PDF results stay as they were.
- **"I couldn't find this in your documents".** An answer is marked not found when the model
  opens with "The documents do not cover this." (it is told to, instead of using outside
  knowledge) or when fewer than a third of its statements are backed by the PDFs. The chat then
  shows a warning above it (suggesting all PDFs if only some were chosen) and the confidence is
  capped at 20%. The answer is still shown, because the related passages can be useful.
- **The chosen-PDFs part of the confidence applies to comparison questions only** ("difference",
  "compare", "both", "vs"...). "What is X?" may rightly be answered from one PDF.

- **A word that is in every chunk scores 0 in keyword search.** This is how the `rank_bm25`
  library behaves on a very small project (a few chunks). Semantic search is unaffected, and it
  does not happen on real documents.
- **The sources arrive after the text.** The answer streams live, but citations, quotes and
  follow-ups are built from the finished answer, so the "Adding sources…" step takes a few
  seconds at the end (longer for answers with many citations).
- **Confidence checks the answer against the PDFs, by wording and numbers.** Each statement must
  share most of its words with the passages it cites, and every number in it must appear there
  (otherwise a cross-encoder judges whether the passage backs it). It catches wrong numbers and
  claims the PDFs never make, but it cannot catch a statement that reuses the PDF's words with
  the meaning reversed. It costs no extra model requests.
- **Contradictions compare every pair of documents.** Fine for a handful, quadratic for many.
- **Timeline years are a best guess from the first pages.** They come from copyright and
  publication notices, dated first-page lines, and the file name, and each timeline card says which.
  A document with none of those shows as "Undated". A 2009 book that only prints an old
  copyright year would be dated to that year.
- **One year per document.** A long book gets a single date, so a timeline of one document is a
  point, not a history (its claims now span the whole book, but all sit under one year). The
  Timeline is most useful across several documents from different years.
- **Timeline claims come from about 8 sampled passages.** They are spread evenly across the
  document, so a topic that is covered only in one chapter can be missed, and a sampled passage
  can start or end mid-sentence.
- **Slide decks give less to work with.** Pages with a few words make weak passages for the
  contradiction detector and for citations.
- **SQLite is single-writer.** Use PostgreSQL (`DATABASE_URL`) for production.
- **Follow-ups are rewritten before searching, but only when they look like follow-ups.** A
  question with a back-reference ("it", "that", "the second one", "more simply", "why?") is
  rewritten using the last two turns, at the cost of one short model call (about 0.6 s). A
  follow-up that has none of those cues is searched as written. If the rewrite fails or is cut
  off, the original question is used. On the book, "say that more simply?" went from 0 of 3
  relevant passages to 3 of 3.
- **Each question costs several GROQ requests** (answer, exact quotes, follow-up suggestions,
  and a rewrite for follow-ups). On a free tier with a daily request cap (100 per day for
  `openai/gpt-oss-120b` when this was written) that is roughly 20-30 questions a day, and
  about as many again on the backup model.
- **Backup answers are a little less detailed.** `openai/gpt-oss-20b` is a smaller model. It
  is also the RAGAS judge, so the Sunday RAGAS run uses some of the same daily allowance.
- **Upload progress is checked every 2 s, not pushed.** It runs in a Streamlit fragment, so the
  rest of the page stays responsive, but a finished job can show up to 2 s late.

---

## Why Any Topic, Any Pages, Any Number of PDFs

- **Any topic:** Uses general-purpose embeddings (fastembed / ONNX MiniLM) — not domain-specific. Same system works for legal, medical, finance, engineering, or any other field.
- **Any number of pages:** PyMuPDF streams one page at a time. Peak RAM = 1 page. Always.
- **Any number of PDFs:** Each PDF is an independent Celery task. FAISS shards scale to millions of chunks. Query speed stays O(log n) regardless of how many docs are indexed.
