"""
The test questions ("golden set") of a project, and how to create them.

Stored as data/eval/<project_id>/golden_set.json (inside the data folder, so it stays with
the project's PDFs and is not part of the code). Each question:

    {"id": "q3", "question": "...", "type": "fact" | "not_in_docs",
     "doc": "report.pdf", "doc_id": "...", "pages": [12],
     "answer": "a short reference answer", "facts": ["4,000 IU", "adults"],
     "source": "generated" | "manual"}

`facts` are short phrases copied word-for-word from the PDF that a correct answer must
state. They make the answer check exact and free (no AI judge needed).

Creating a set (one AI request for every PASSAGES_PER_CALL passages):
  1. take passages spread across every document (app/reasoning/doc_sampling.py);
  2. the model writes one self-contained question per passage, its answer, and the key
     facts copied from the passage;
  3. a question is kept only if its facts really are in the passage (made-up facts are
     dropped) and it does not lean on the passage ("this section", "the author" ...);
  4. a few questions the PDFs cannot answer are added, to test that the app says so.
You can edit the file by hand afterwards: a hand-checked set is worth more than a big one.
"""
import json
import logging
import os
import re
from datetime import datetime
from typing import List, Optional

from app.config import settings
from app.evaluation.metrics import fact_in
from app.reasoning.doc_sampling import sample_passages
from app.storage import models
from app.storage.db import SessionLocal
from app.storage.project_names import check_project_id

logger = logging.getLogger(__name__)

EVAL_DIR = os.path.join(os.path.dirname(settings.DB_DIR.rstrip("/\\")) or "data", "eval")
PASSAGES_PER_CALL = 4
MIN_PASSAGE_WORDS = 60

# Questions no ordinary document collection answers; one is skipped if its key word
# happens to occur in the project's text.
_OUT_OF_SCOPE = [
    ("What is the recommended daily intake of vitamin D for adults?", "vitamin"),
    ("Who won the 2018 FIFA World Cup?", "fifa"),
    ("What is the boiling point of tungsten?", "tungsten"),
    ("What is the population of Iceland?", "iceland"),
]

_VAGUE = re.compile(r"\b(this|the) (passage|text|section|excerpt|document|paper|chapter|slide|figure|table)\b"
                    r"|\b(the author|the authors|above|below)\b", re.IGNORECASE)

_PROMPT = """You are writing test questions for a document question-answering system.
For EACH passage below write ONE question that the passage answers.

Rules:
- The question must make sense on its own, without seeing the passage: name the subject
  (e.g. "In the LPCMCI algorithm, ..." or "In Pearl's account of d-separation, ..."),
  never "this passage", "the text", "the author" or "the figure".
- Ask about one specific fact: a number, a name, a definition, a cause, a result.
- "answer": the correct answer in one short sentence.
- "facts": 1-3 short phrases (1-5 words each) copied WORD FOR WORD from the passage that a
  correct answer must contain (numbers, names, key terms).
- If a passage has no clear fact to ask about, return null for it.

{passages}

Return ONLY a JSON list with one entry per passage, in order:
[{{"question": "...", "answer": "...", "facts": ["...", "..."]}}, null, ...]"""


def project_dir(project_id: str) -> str:
    return os.path.join(EVAL_DIR, check_project_id(project_id))


def set_path(project_id: str) -> str:
    return os.path.join(project_dir(project_id), "golden_set.json")


def load_set(project_id: str) -> Optional[dict]:
    path = set_path(project_id)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_set(project_id: str, data: dict) -> str:
    os.makedirs(project_dir(project_id), exist_ok=True)
    path = set_path(project_id)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    return path


def _parse_list(raw: str) -> list:
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def _clean_item(item, passage_text: str) -> Optional[dict]:
    """A generated question, or None if it is unusable (vague, or facts not in the passage)."""
    if not isinstance(item, dict):
        return None
    q = str(item.get("question") or "").strip()
    if len(q.split()) < 5 or _VAGUE.search(q):
        return None
    facts = [str(f).strip() for f in item.get("facts") or [] if str(f).strip()]
    facts = [f for f in facts if len(f.split()) <= 8 and fact_in(f, passage_text)]
    if not facts:
        return None
    return {"question": q, "answer": str(item.get("answer") or "").strip(), "facts": facts[:3]}


def _ask_model(prompt: str) -> str:
    from langchain_groq import ChatGroq
    llm = ChatGroq(model=settings.GROQ_MODEL, api_key=settings.GROQ_API_KEY,
                   temperature=0.2, max_tokens=1500, max_retries=2)
    return llm.invoke(prompt).content


def generate_set(project_id: str, per_doc: int = 4, ask=None) -> dict:
    """
    Create a golden set from the project's documents and save it. Identical copies of a
    document are used once. Returns the saved set. `ask` replaces the model (tests).
    """
    ask = ask or _ask_model
    db = SessionLocal()
    try:
        docs = (db.query(models.Document)
                .filter_by(project_id=project_id, status="indexed")
                .order_by(models.Document.upload_date).all())
        seen_hash, passages = set(), []                      # (doc, page, text)
        for doc in docs:
            if doc.content_hash:
                if doc.content_hash in seen_hash:
                    continue
                seen_hash.add(doc.content_hash)
            rows = [(c.page_number, c.text) for c in db.query(models.Chunk)
                    .filter_by(doc_id=doc.doc_id, level=3).all()
                    if (c.section or "") not in ("table", "figure")]
            for page, text in sample_passages(rows, k=per_doc, max_chars=1400):
                if len(text.split()) >= MIN_PASSAGE_WORDS:
                    passages.append((doc, page, text))

        questions: List[dict] = []
        for i in range(0, len(passages), PASSAGES_PER_CALL):
            batch = passages[i:i + PASSAGES_PER_CALL]
            listing = "\n\n".join(f"Passage {n + 1} (from \"{d.filename}\", page {p}):\n{t}"
                                  for n, (d, p, t) in enumerate(batch))
            try:
                items = _parse_list(ask(_PROMPT.format(passages=listing)))
            except Exception as e:
                logger.warning(f"[eval] question generation failed for a batch: {e}")
                continue
            for (doc, page, text), item in zip(batch, items):
                clean = _clean_item(item, text)
                if clean:
                    questions.append({**clean, "type": "fact", "doc": doc.filename,
                                      "doc_id": doc.doc_id, "pages": [page], "source": "generated"})

        # Questions the PDFs cannot answer (skip one whose key word occurs in the project)
        added = 0
        for question, word in _OUT_OF_SCOPE:
            if added >= 2:
                break
            hit = (db.query(models.Chunk.chunk_id)
                   .filter(models.Chunk.project_id == project_id, models.Chunk.text.ilike(f"%{word}%"))
                   .first())
            if hit:
                continue
            questions.append({"question": question, "type": "not_in_docs", "answer": "",
                              "facts": [], "pages": [], "doc": "", "doc_id": "", "source": "generated"})
            added += 1
    finally:
        db.close()

    for n, q in enumerate(questions, start=1):
        q["id"] = f"q{n}"
    data = {"project_id": project_id, "created_at": datetime.utcnow().isoformat(timespec="seconds"),
            "model": settings.GROQ_MODEL, "questions": questions}
    save_set(project_id, data)
    logger.info(f"[eval] golden set for {project_id}: {len(questions)} question(s) from {len(passages)} passage(s)")
    return data
