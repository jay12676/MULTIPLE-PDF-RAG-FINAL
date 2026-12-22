import logging
import os
import pickle
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

import faiss
import numpy as np

from app.config import settings
from app.storage.project_names import project_index_dir

logger = logging.getLogger(__name__)


def _file_signature(path: str) -> tuple:
    """
    Identity of a file's current contents: (mtime in ns, size, inode).
    Plain mtime can look identical for two quick writes; this cannot.
    """
    st = os.stat(path)
    return (st.st_mtime_ns, st.st_size, st.st_ino)


class VectorStore:
    """
    FAISS HNSW index, one shard per project_id.

    - Loaded lazily from disk on first access.
    - Re-loaded automatically when another process (the Celery worker, or the
      API after a delete) has written a newer version, and dropped when the
      files were removed by another process.
    - Files are written atomically (temp file + rename), so a reader never sees
      a half-written index.
    - WRITERS must hold app.storage.locks.project_lock(project_id) so that two
      uploads / a delete cannot interleave. Readers (search) need no lock.

    Why HNSW?
      Approximate nearest-neighbour search in O(log n) time.
      Fast enough for millions of chunks without needing a GPU.
    """

    DIMENSION = 384          # must match embedder output
    HNSW_M = 32              # connections per node (higher = more accurate, more RAM)
    EF_CONSTRUCTION = 200    # build-time accuracy
    EF_SEARCH = 50           # query-time accuracy
    BRUTE_FORCE_MAX = 5000   # restricted to this many vectors or fewer: score them all exactly

    def __init__(self):
        self._indexes: dict[str, faiss.Index] = {}
        # position-in-FAISS-index -> chunk_id  (per project)
        self._id_maps: dict[str, List[str]] = {}
        # signature of the index file as last loaded/saved — detects other processes' writes
        self._mtimes: dict[str, float] = {}
        # protects the dicts above between threads of this process
        self._mutex = threading.RLock()

    # ------------------------------------------------------------------
    # Write  (callers hold project_lock)
    # ------------------------------------------------------------------

    def add_batch(
        self,
        project_id: str,
        embeddings: np.ndarray,      # shape (N, 384)
        chunk_ids: List[str],
    ) -> List[int]:
        """
        Add embeddings to the in-memory index WITHOUT saving to disk.
        Call flush(project_id) once after all batches are added.
        Returns the FAISS position assigned to each chunk.
        """
        with self._mutex:
            self._load(project_id)
            start_pos = self._indexes[project_id].ntotal
            if len(chunk_ids):
                self._indexes[project_id].add(embeddings)
                self._id_maps[project_id].extend(chunk_ids)
            return list(range(start_pos, start_pos + len(chunk_ids)))

    def flush(self, project_id: str):
        """Persist the current in-memory index to disk (atomically)."""
        with self._mutex:
            if project_id in self._indexes:
                self._save(project_id)

    def retain(
        self, project_id: str, keep_ids: Set[str]
    ) -> Tuple[Dict[str, int], List[str]]:
        """
        Shrink the index to the chunks in `keep_ids` WITHOUT re-embedding:
        the stored vectors are read back out of the existing index and a new
        index is built from them. (Used when a document is deleted.)

        Returns:
          positions - {chunk_id: new FAISS position} for every kept chunk
          missing   - ids in keep_ids that had no vector (caller must embed them)
        """
        with self._mutex:
            self._load(project_id)
            old = self._indexes[project_id]
            id_map = self._id_maps[project_id]

            if old.ntotal != len(id_map):
                logger.warning(
                    f"[vector_store] {project_id}: index/id-map size mismatch "
                    f"({old.ntotal} vs {len(id_map)}) — rebuilding from scratch"
                )
                self._reset(project_id)
                return {}, list(keep_ids)

            seen: Set[str] = set()
            keep_pos: List[int] = []
            for pos, cid in enumerate(id_map):
                if cid in keep_ids and cid not in seen:
                    seen.add(cid)
                    keep_pos.append(pos)

            new_index = self._new_index()
            if keep_pos:
                vectors = old.reconstruct_n(0, old.ntotal)
                new_index.add(np.ascontiguousarray(vectors[keep_pos], dtype=np.float32))
            new_map = [id_map[p] for p in keep_pos]

            self._indexes[project_id] = new_index
            self._id_maps[project_id] = new_map
            self._save(project_id)

            positions = {cid: i for i, cid in enumerate(new_map)}
            missing = [cid for cid in keep_ids if cid not in positions]
            return positions, missing

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(
        self,
        project_id: str,
        query_embedding: np.ndarray,   # shape (1, 384)
        top_k: int = 50,
        allowed_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Returns list of (chunk_id, score) sorted best-first.
        The score is the squared distance to the query: SMALLER = more relevant.

        `allowed_ids` restricts the search to those chunks (a document picker). The filter
        is applied inside the search, so a large document cannot crowd a small one out.
        """
        with self._mutex:
            self._load(project_id)
            index = self._indexes[project_id]
            id_map = self._id_maps[project_id]

        if index.ntotal == 0:
            return []

        if allowed_ids is not None:
            return self._search_subset(index, id_map, query_embedding, top_k, allowed_ids)

        k = min(top_k, index.ntotal)
        scores, positions = index.search(query_embedding, k)

        results = []
        for score, pos in zip(scores[0], positions[0]):
            if 0 <= pos < len(id_map):
                results.append((id_map[pos], float(score)))
        return results

    def _search_subset(self, index, id_map, query_embedding, top_k, allowed_ids):
        """Best chunks among `allowed_ids` only."""
        positions = [i for i, cid in enumerate(id_map) if i < index.ntotal and cid in allowed_ids]
        if not positions:
            return []
        k = min(top_k, len(positions))
        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)

        if len(positions) <= self.BRUTE_FORCE_MAX:
            # Small enough to be exact: measure the distance to every allowed vector.
            vectors = np.vstack([index.reconstruct(i) for i in positions])
            distance = ((vectors - query) ** 2).sum(axis=1)
            best = np.argsort(distance)[:k]
            return [(id_map[positions[i]], float(distance[i])) for i in best]

        # Very large selection: let FAISS filter while it walks the graph.
        params = faiss.SearchParametersHNSW()
        params.sel = faiss.IDSelectorBatch(np.asarray(positions, dtype=np.int64))
        params.efSearch = max(self.EF_SEARCH, min(4 * k, 1000))
        scores, found = index.search(query, k, params=params)
        return [
            (id_map[pos], float(score))
            for score, pos in zip(scores[0], found[0])
            if 0 <= pos < len(id_map)
        ]

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_project(self, project_id: str):
        """Remove all vectors for a project from memory and disk."""
        with self._mutex:
            self._indexes.pop(project_id, None)
            self._id_maps.pop(project_id, None)
            self._mtimes.pop(project_id, None)
            for path in [self._index_path(project_id), self._map_path(project_id)]:
                if os.path.exists(path):
                    os.remove(path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _project_dir(self, project_id: str) -> str:
        path = project_index_dir(project_id)          # refuses names like "../x"
        os.makedirs(path, exist_ok=True)
        return path

    def _index_path(self, project_id: str) -> str:
        return os.path.join(self._project_dir(project_id), "faiss.index")

    def _map_path(self, project_id: str) -> str:
        return os.path.join(self._project_dir(project_id), "chunk_ids.pkl")

    def _new_index(self) -> faiss.Index:
        index = faiss.IndexHNSWFlat(self.DIMENSION, self.HNSW_M)
        index.hnsw.efConstruction = self.EF_CONSTRUCTION
        index.hnsw.efSearch = self.EF_SEARCH
        return index

    def _reset(self, project_id: str):
        """Start from an empty in-memory index (nothing on disk is touched)."""
        self._indexes[project_id] = self._new_index()
        self._id_maps[project_id] = []
        self._mtimes[project_id] = -1

    def _read_from_disk(self, project_id: str, mtime: tuple) -> bool:
        """
        Load index + id map. They are two files replaced one after the other, so
        a reader can briefly see a new map with the old index; retry until the
        sizes agree. Returns False if a consistent pair could not be read.
        """
        index_path, map_path = self._index_path(project_id), self._map_path(project_id)
        for _ in range(8):
            try:
                index = faiss.read_index(index_path)
                with open(map_path, "rb") as f:
                    id_map = pickle.load(f)
            except (OSError, EOFError, RuntimeError, pickle.UnpicklingError):
                time.sleep(0.2)
                continue
            if index.ntotal == len(id_map):
                index.hnsw.efSearch = self.EF_SEARCH
                self._indexes[project_id] = index
                self._id_maps[project_id] = id_map
                self._mtimes[project_id] = mtime
                return True
            time.sleep(0.2)
        return False

    def _load(self, project_id: str):
        """
        Make the in-memory copy match disk:
          - first access            -> load from disk (or start empty)
          - disk file is newer      -> reload (another process wrote it)
          - files were deleted      -> drop our stale copy
        """
        index_path = self._index_path(project_id)
        map_path   = self._map_path(project_id)

        if os.path.exists(index_path) and os.path.exists(map_path):
            current_mtime = _file_signature(index_path)
            if (project_id not in self._indexes
                    or self._mtimes.get(project_id, -1) != current_mtime):
                if not self._read_from_disk(project_id, current_mtime):
                    logger.warning(f"[vector_store] {project_id}: could not read a consistent index")
                    if project_id not in self._indexes:
                        self._reset(project_id)
        elif project_id in self._indexes and self._mtimes.get(project_id, -1) != -1:
            # We had loaded/saved it, but the files are gone: another process deleted
            # the project. Keeping our copy would resurrect deleted documents.
            logger.info(f"[vector_store] {project_id}: files removed elsewhere — dropping stale copy")
            self._reset(project_id)
        elif project_id not in self._indexes:
            self._reset(project_id)

    def _save(self, project_id: str):
        """Atomically persist index and id map (temp file, then rename)."""
        index_path, map_path = self._index_path(project_id), self._map_path(project_id)
        tag = f".{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_index, tmp_map = index_path + tag, map_path + tag
        try:
            faiss.write_index(self._indexes[project_id], tmp_index)
            with open(tmp_map, "wb") as f:
                pickle.dump(self._id_maps[project_id], f)
            os.replace(tmp_map, map_path)
            os.replace(tmp_index, index_path)
        finally:
            for tmp in (tmp_index, tmp_map):
                if os.path.exists(tmp):
                    os.remove(tmp)
        self._mtimes[project_id] = _file_signature(index_path)


# Singleton — one VectorStore shared across the whole app
vector_store = VectorStore()
