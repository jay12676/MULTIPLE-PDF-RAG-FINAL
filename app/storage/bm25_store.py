import logging
import os
import pickle
import re
import threading
import unicodedata
from typing import Callable, Dict, List, Optional, Set, Tuple

from rank_bm25 import BM25Okapi

from app.config import settings
from app.storage.project_names import project_index_dir

logger = logging.getLogger(__name__)


# Bump this whenever tokenize() changes. An index saved with an older version is
# detected on load and re-tokenised from the chunk text kept in SQLite.
TOKENIZER_VERSION = 3

_WORD     = re.compile(r"\w+(?:[-./]\w+)*")      # a word, optionally joined by - . /
_JOINERS  = re.compile(r"[-./]")
_POSSESSIVE = re.compile(r"(?<=\w)['\u2019]s\b")
# A word broken across two lines by the PDF: "con- troversy", "con-\ntroversy".
# The second half starts with a small letter; "pre- and post-test" is a real phrase, not a break.
_LINE_BREAK_HYPHEN = re.compile(r"(\w+)-(?:[ \t]*\r?\n[ \t]*|[ \t]+)(?!(?:and|or|nor|to)\b)([a-z]\w*)")


def _join_line_breaks(text: str) -> str:
    """
    "con- troversy" -> "controversy con-troversy": the joined word is what people search
    for, and the hyphenated form is kept in case it was a real compound ("well- known").
    Only a hyphen followed by a space or line break is touched; "d-separation" is not.
    """
    def fix(m):
        return f"{m.group(1)}{m.group(2)} {m.group(1)}-{m.group(2)}"
    return _LINE_BREAK_HYPHEN.sub(fix, text)


def tokenize(text: str) -> List[str]:
    """
    Split text into BM25 tokens.

    The old tokenizer was `text.lower().split()`, which left punctuation glued to
    words: "FDA," and "(DAG)" were different tokens from "FDA" and "DAG", so a query
    for the bare word missed every chunk where it sat next to a comma, a full stop
    or a bracket (13-30% of chunks for ordinary words, 87% for "(DAG)").

      - Unicode is normalised first, so PDF ligatures match ("\ufb01nding" -> "finding")
      - lower-cased, punctuation dropped, possessives removed ("Pearl's" -> "pearl")
      - words joined by - . / keep the whole term AND each part, so both
        "d-separation" and "separation" match, and "ICD-10", "18.5", "U.S." stay exact
      - a word the PDF broke over two lines ("con- troversy") is joined back ("controversy")
    """
    text = _join_line_breaks(unicodedata.normalize("NFKC", text)).casefold()
    text = _POSSESSIVE.sub("", text)
    tokens: List[str] = []
    for m in _WORD.finditer(text):
        word = m.group()
        parts = [p for p in _JOINERS.split(word) if p]
        if len(parts) > 1:
            tokens.append(word)
        tokens.extend(parts)
    return tokens


def _legacy_tokenize(text: str) -> List[str]:
    """The version-1 tokenizer. Only used to stay consistent with an old index until it is upgraded."""
    return text.lower().split()


def _file_signature(path: str) -> tuple:
    """
    Identity of a file's current contents: (mtime in ns, size, inode).
    Plain mtime can look identical for two quick writes; this cannot.
    """
    st = os.stat(path)
    return (st.st_mtime_ns, st.st_size, st.st_ino)


class BM25Store:
    """
    Keyword-based search index (one per project_id).
    Stored as a pickle file on disk alongside the FAISS index.

    Why BM25 alongside FAISS?
    ─────────────────────────
    FAISS works on meaning  → "medication side effects" matches "drug adverse reactions"
    BM25  works on words    → "FDA" only matches chunks that literally contain "FDA"

    BM25 is critical for:
      • Exact names     — person names, company names, drug names
      • Acronyms        — FDA, RCT, GDP, API, NLP
      • Specific codes  — ICD-10 codes, legal article numbers
      • Unique IDs      — contract numbers, case IDs

    Both indexes are searched on every query.
    Results are merged using Reciprocal Rank Fusion (done in hybrid_search.py).

    Concurrency: WRITERS must hold app.storage.locks.project_lock(project_id).
    The file is written atomically, and a copy deleted/updated by another process
    is detected via its mtime, exactly like the vector store.
    """

    def __init__(self):
        # project_id → BM25Okapi index
        self._indexes: dict[str, BM25Okapi] = {}
        # project_id → list of chunk_ids (position matches BM25 corpus position)
        self._chunk_ids: dict[str, List[str]] = {}
        # project_id → tokenized corpus (needed to rebuild index on new additions)
        self._corpus: dict[str, List[List[str]]] = {}
        # signature of the pickle as last loaded/saved — detects other processes' writes
        self._mtimes: dict[str, float] = {}
        # project_id → tokenizer version the stored corpus was built with
        self._versions: dict[str, int] = {}
        self._mutex = threading.RLock()

    # ------------------------------------------------------------------
    # Write  (callers hold project_lock)
    # ------------------------------------------------------------------

    def add(
        self,
        project_id: str,
        texts: List[str],
        chunk_ids: List[str],
    ):
        """
        Add a batch of chunks to the BM25 index for a project.
        Rebuilds the full index after adding (BM25Okapi is not incremental).

        Empty-tokenized chunks are excluded: they can never match a keyword
        query, and BM25Okapi raises ZeroDivisionError on an empty corpus.
        Chunk ids that are already indexed are skipped (safe to retry).
        """
        with self._mutex:
            self._load(project_id)

            # Use the tokenizer the stored corpus was built with, so one index never
            # mixes two token formats (an outdated index is upgraded by rebuild()).
            tokenizer = self._tokenizer_for(project_id)
            existing = set(self._chunk_ids[project_id])
            for text, cid in zip(texts, chunk_ids):
                if cid in existing:
                    continue
                tokens = tokenizer(text)
                if tokens:
                    self._corpus[project_id].append(tokens)
                    self._chunk_ids[project_id].append(cid)
                    existing.add(cid)

            if self._corpus[project_id]:
                self._indexes[project_id] = BM25Okapi(self._corpus[project_id])

            self._save(project_id)

    def retain(self, project_id: str, keep_ids: Set[str]) -> Set[str]:
        """
        Shrink the index to the chunks in `keep_ids` WITHOUT re-tokenising
        (the tokenised corpus is already stored). Used when a document is deleted.
        Returns the set of chunk ids that are still indexed.
        """
        with self._mutex:
            self._load(project_id)

            seen: Set[str] = set()
            new_ids: List[str] = []
            new_corpus: List[List[str]] = []
            for cid, tokens in zip(self._chunk_ids[project_id], self._corpus[project_id]):
                if cid in keep_ids and cid not in seen:
                    seen.add(cid)
                    new_ids.append(cid)
                    new_corpus.append(tokens)

            if not new_corpus:
                self.delete_project(project_id)
                return set()

            self._chunk_ids[project_id] = new_ids
            self._corpus[project_id]    = new_corpus
            self._indexes[project_id]   = BM25Okapi(new_corpus)
            self._save(project_id)
            return seen

    def is_outdated(self, project_id: str) -> bool:
        """True if this project's keyword index was built with an older tokenizer."""
        with self._mutex:
            self._load(project_id)
            return (bool(self._corpus.get(project_id))
                    and self._versions.get(project_id, TOKENIZER_VERSION) != TOKENIZER_VERSION)

    def rebuild(self, project_id: str, texts: Dict[str, str]) -> int:
        """
        Re-tokenise the whole project from `texts` ({chunk_id: text}) with the current
        tokenizer. No embedding is involved. Callers hold project_lock(project_id).
        Returns the number of chunks indexed.
        """
        with self._mutex:
            corpus: List[List[str]] = []
            ids: List[str] = []
            for cid, text in texts.items():
                tokens = tokenize(text)
                if tokens:
                    corpus.append(tokens)
                    ids.append(cid)

            if not corpus:
                self.delete_project(project_id)
                return 0

            self._chunk_ids[project_id] = ids
            self._corpus[project_id]    = corpus
            self._indexes[project_id]   = BM25Okapi(corpus)
            self._versions[project_id]  = TOKENIZER_VERSION
            self._save(project_id)
            return len(ids)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(
        self,
        project_id: str,
        query: str,
        top_k: int = 50,
        allowed_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Returns list of (chunk_id, score) sorted best-first.
        Only returns chunks with score > 0 (i.e. at least one keyword matched).
        `allowed_ids` restricts the result to those chunks (a document picker).
        """
        with self._mutex:
            self._load(project_id)
            index = self._indexes.get(project_id)
            chunk_ids = self._chunk_ids[project_id]
            tokenizer = self._tokenizer_for(project_id)

        if index is None:
            return []

        tokenized_query = tokenizer(query)
        scores = index.get_scores(tokenized_query)

        candidates = range(len(scores))
        if allowed_ids is not None:
            candidates = [i for i in candidates if i < len(chunk_ids) and chunk_ids[i] in allowed_ids]

        # sort indices by score descending, keep top_k
        ranked = sorted(candidates, key=lambda i: scores[i], reverse=True)[:top_k]

        return [
            (chunk_ids[i], float(scores[i]))
            for i in ranked
            if scores[i] > 0 and i < len(chunk_ids)
        ]

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_project(self, project_id: str):
        """Remove BM25 index for a project from memory and disk."""
        with self._mutex:
            self._indexes.pop(project_id, None)
            self._chunk_ids.pop(project_id, None)
            self._corpus.pop(project_id, None)
            self._mtimes.pop(project_id, None)
            self._versions.pop(project_id, None)

            path = self._store_path(project_id)
            if os.path.exists(path):
                os.remove(path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _tokenizer_for(self, project_id: str) -> Callable[[str], List[str]]:
        """The tokenizer that matches how this project's stored corpus was built."""
        if self._versions.get(project_id, TOKENIZER_VERSION) == TOKENIZER_VERSION:
            return tokenize
        return _legacy_tokenize

    def _store_path(self, project_id: str) -> str:
        dir_path = project_index_dir(project_id)      # refuses names like "../x"
        os.makedirs(dir_path, exist_ok=True)
        return os.path.join(dir_path, "bm25.pkl")

    def _reset(self, project_id: str):
        self._indexes[project_id]   = None
        self._chunk_ids[project_id] = []
        self._corpus[project_id]    = []
        self._mtimes[project_id]    = -1
        self._versions[project_id]  = TOKENIZER_VERSION

    def _load(self, project_id: str):
        """
        Make the in-memory copy match disk:
          - first access        -> load from disk (or start empty)
          - disk file is newer  -> reload (another process wrote it)
          - file was deleted    -> drop our stale copy
        """
        path = self._store_path(project_id)
        if os.path.exists(path):
            current_mtime = _file_signature(path)
            if (project_id not in self._indexes
                    or self._mtimes.get(project_id, -1) != current_mtime):
                try:
                    with open(path, "rb") as f:
                        data = pickle.load(f)
                except (OSError, EOFError, pickle.UnpicklingError) as e:
                    logger.warning(f"[bm25_store] {project_id}: could not read index: {e}")
                    if project_id not in self._indexes:
                        self._reset(project_id)
                    return
                self._indexes[project_id]   = data["index"]
                self._chunk_ids[project_id] = data["chunk_ids"]
                self._corpus[project_id]    = data["corpus"]
                # files written before versioning used the whitespace tokenizer (version 1)
                self._versions[project_id]  = data.get("tokenizer", 1)
                self._mtimes[project_id]    = current_mtime
        elif project_id in self._indexes and self._mtimes.get(project_id, -1) != -1:
            # Loaded/saved before, but the file is gone: another process deleted the
            # project. Keeping our copy would resurrect deleted documents.
            logger.info(f"[bm25_store] {project_id}: file removed elsewhere — dropping stale copy")
            self._reset(project_id)
        elif project_id not in self._indexes:
            self._reset(project_id)

    def _save(self, project_id: str):
        """Atomically persist index, chunk IDs, and corpus to disk."""
        path = self._store_path(project_id)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp, "wb") as f:
                pickle.dump(
                    {
                        "index":     self._indexes[project_id],
                        "chunk_ids": self._chunk_ids[project_id],
                        "corpus":    self._corpus[project_id],
                        "tokenizer": self._versions.get(project_id, TOKENIZER_VERSION),
                    },
                    f,
                )
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        self._mtimes[project_id] = _file_signature(path)


# Singleton — shared across the whole app
bm25_store = BM25Store()
