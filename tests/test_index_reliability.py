"""
Regression tests for the index reliability fixes.

Run inside the backend/worker container (needs Redis, FAISS and the app imports):

    docker compose exec -T backend python -m unittest tests.test_index_reliability -v
    # or, if the tests folder is not in the image:
    docker compose exec -T backend python - < tests/test_index_reliability.py

Every test uses its own throwaway project id and index folder, and cleans up.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import uuid

import numpy as np

from app.config import settings


def _unit_vectors(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 384)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class _IsolatedIndexDir(unittest.TestCase):
    """Point INDEX_DIR at a temp folder so tests never touch real indexes."""

    def setUp(self):
        self._orig_dir = settings.INDEX_DIR
        self._tmp = tempfile.mkdtemp(prefix="reltest-")
        settings.INDEX_DIR = self._tmp
        self.pid = f"reltest-{uuid.uuid4().hex[:8]}"

    def tearDown(self):
        settings.INDEX_DIR = self._orig_dir
        shutil.rmtree(self._tmp, ignore_errors=True)


class VectorStoreTests(_IsolatedIndexDir):

    def _store(self):
        from app.storage.vector_store import VectorStore
        return VectorStore()

    def test_concurrent_adds_get_unique_correct_positions(self):
        """Two threads adding to one project must never get overlapping positions."""
        from app.storage.locks import project_lock
        store = self._store()
        vecs = _unit_vectors(200)
        ids = [f"c{i}" for i in range(200)]
        out = {}

        def worker(name, lo, hi):
            for start in range(lo, hi, 10):
                with project_lock(self.pid):
                    pos = store.add_batch(self.pid, vecs[start:start + 10], ids[start:start + 10])
                    store.flush(self.pid)
                out.setdefault(name, []).extend(pos)

        t1 = threading.Thread(target=worker, args=("a", 0, 100))
        t2 = threading.Thread(target=worker, args=("b", 100, 200))
        t1.start(); t2.start(); t1.join(); t2.join()

        all_pos = out["a"] + out["b"]
        self.assertEqual(sorted(all_pos), list(range(200)), "positions overlap or have gaps")
        # every vector must come back as itself
        for i in (0, 57, 99, 100, 150, 199):
            hit = store.search(self.pid, vecs[i:i + 1], top_k=1)[0][0]
            self.assertEqual(hit, ids[i])

    def test_stale_copy_dropped_when_another_process_deletes_project(self):
        """The worker must not keep serving (or re-saving) an index the API deleted."""
        api, worker = self._store(), self._store()
        vecs = _unit_vectors(10)
        api.add_batch(self.pid, vecs, [f"old{i}" for i in range(10)]); api.flush(self.pid)

        self.assertEqual(len(worker.search(self.pid, vecs[:1], top_k=3)), 3)  # worker loads it

        api.delete_project(self.pid)                                          # API deletes it

        self.assertEqual(worker.search(self.pid, vecs[:1], top_k=3), [],
                         "worker still serves deleted documents")
        new = _unit_vectors(2, seed=5)
        pos = worker.add_batch(self.pid, new, ["new0", "new1"])
        self.assertEqual(pos, [0, 1], "worker appended to its stale copy")

    def test_other_process_write_is_picked_up(self):
        api, worker = self._store(), self._store()
        vecs = _unit_vectors(5)
        worker.search(self.pid, vecs[:1], top_k=1)                            # empty
        time.sleep(0.05)
        api.add_batch(self.pid, vecs, [f"c{i}" for i in range(5)]); api.flush(self.pid)
        self.assertEqual(worker.search(self.pid, vecs[2:3], top_k=1)[0][0], "c2")

    def test_retain_keeps_vectors_without_reembedding(self):
        store = self._store()
        vecs = _unit_vectors(20)
        ids = [f"c{i}" for i in range(20)]
        store.add_batch(self.pid, vecs, ids); store.flush(self.pid)

        keep = {c for i, c in enumerate(ids) if i % 4 != 0}                   # drop 5 of 20
        positions, missing = store.retain(self.pid, keep)

        self.assertEqual(missing, [])
        self.assertEqual(sorted(positions.values()), list(range(15)))
        for cid in ("c1", "c7", "c19"):
            self.assertEqual(store.search(self.pid, vecs[int(cid[1:]):int(cid[1:]) + 1], top_k=1)[0][0], cid)
        deleted_hits = {h for h, _ in store.search(self.pid, vecs[0:1], top_k=15)}
        self.assertNotIn("c0", deleted_hits)

    def test_retain_reports_chunks_without_a_vector(self):
        store = self._store()
        store.add_batch(self.pid, _unit_vectors(3), ["a", "b", "c"]); store.flush(self.pid)
        positions, missing = store.retain(self.pid, {"a", "b", "zzz"})
        self.assertEqual(set(positions), {"a", "b"})
        self.assertEqual(missing, ["zzz"])

    def test_files_are_written_atomically(self):
        store = self._store()
        store.add_batch(self.pid, _unit_vectors(3), ["a", "b", "c"]); store.flush(self.pid)
        leftovers = [f for f in os.listdir(os.path.join(self._tmp, self.pid)) if f.endswith(".tmp")]
        self.assertEqual(leftovers, [])


class BM25StoreTests(_IsolatedIndexDir):

    def test_retain_and_stale_detection(self):
        from app.storage.bm25_store import BM25Store
        api, worker = BM25Store(), BM25Store()
        api.add(self.pid, ["alpha beta", "gamma delta", "alpha omega", "kappa lambda", "sigma tau"],
                ["c1", "c2", "c3", "c4", "c5"])
        self.assertEqual({c for c, _ in worker.search(self.pid, "alpha", top_k=5)}, {"c1", "c3"})

        kept = api.retain(self.pid, {"c1", "c2", "c4", "c5"})                  # drop c3
        self.assertEqual(kept, {"c1", "c2", "c4", "c5"})
        ids = [c for c, _ in worker.search(self.pid, "alpha", top_k=5)]
        self.assertEqual(ids, ["c1"], "worker did not see the retained index")

        api.delete_project(self.pid)
        self.assertEqual(worker.search(self.pid, "alpha", top_k=5), [])

    def test_add_is_idempotent(self):
        from app.storage.bm25_store import BM25Store
        s = BM25Store()
        docs = ["one two", "three four", "five six", "seven eight"]
        ids = ["c1", "c2", "c3", "c4"]
        s.add(self.pid, docs, ids)
        s.add(self.pid, docs, ids)                                            # retry / redelivery
        self.assertEqual(len(s._chunk_ids[self.pid]), 4, "duplicate chunk ids were indexed twice")
        self.assertEqual([c for c, _ in s.search(self.pid, "one", top_k=5)], ["c1"])


class BM25TokenizerTests(_IsolatedIndexDir):

    def test_tokenizer_drops_punctuation_and_keeps_compounds(self):
        from app.storage.bm25_store import tokenize
        toks = tokenize("The FDA, (DAG) approved ICD-10 and d-separation. Pearl\u2019s \ufb01nding was 18.5%.")
        for want in ("fda", "dag", "icd-10", "icd", "10", "d-separation", "separation",
                     "pearl", "finding", "18.5", "18", "5"):
            self.assertIn(want, toks)
        for bad in ("fda,", "(dag)", "s", "pearl\u2019s"):
            self.assertNotIn(bad, toks)

    def test_word_broken_over_two_lines_is_joined(self):
        """A PDF line break inside a word ("con- troversy") must still match "controversy"."""
        from app.storage.bm25_store import tokenize
        for text in ("a con- troversy arose", "a con-\ntroversy arose", "a con-  \n  troversy arose"):
            self.assertIn("controversy", tokenize(text), repr(text))
        self.assertIn("well-known", tokenize("a well- known result"))        # a real compound still matches
        self.assertNotIn("dseparation", tokenize("d-separation"))           # ordinary compounds untouched
        self.assertNotIn("preand", tokenize("pre- and post-test"))          # "pre- and post-" is not a break
        self.assertNotIn("ab", tokenize("A- B"))                            # next part must start lower-case

    def test_broken_word_is_found_by_keyword_search(self):
        from app.storage.bm25_store import BM25Store
        s = BM25Store()
        s.add(self.pid, ["There was much con- troversy about it.", "unrelated one", "unrelated two",
                         "unrelated three", "unrelated four"], ["c1", "c2", "c3", "c4", "c5"])
        self.assertEqual([c for c, _ in s.search(self.pid, "controversy", top_k=5)], ["c1"])

    def test_bare_word_matches_punctuated_text(self):
        """The reported bug: 'FDA' must find a chunk that says 'FDA,' or '(FDA)'."""
        from app.storage.bm25_store import BM25Store
        s = BM25Store()
        s.add(self.pid,
              ["The FDA, however, disagreed.", "Approved by the (FDA) in 2020.", "Plain FDA text",
               "unrelated one", "unrelated two", "unrelated three", "unrelated four"],
              ["c1", "c2", "c3", "c4", "c5", "c6", "c7"])
        for query in ("FDA", "FDA,", "(FDA)", "fda"):
            got = {c for c, _ in s.search(self.pid, query, top_k=10)}
            self.assertEqual(got, {"c1", "c2", "c3"}, f"query {query!r}")

    def test_old_index_is_upgraded_without_mixing_token_formats(self):
        import pickle
        from rank_bm25 import BM25Okapi
        from app.storage.bm25_store import BM25Store, TOKENIZER_VERSION

        texts = {f"c{i}": t for i, t in enumerate(
            ["The FDA, however, disagreed.", "alpha beta", "gamma delta", "kappa lambda",
             "sigma tau", "omega psi"], start=1)}
        # an index exactly as the old code saved it: whitespace tokens, no version key
        corpus = [t.lower().split() for t in texts.values()]
        store = BM25Store()
        with open(store._store_path(self.pid), "wb") as f:
            pickle.dump({"index": BM25Okapi(corpus), "chunk_ids": list(texts), "corpus": corpus}, f)

        self.assertTrue(store.is_outdated(self.pid))
        # until upgraded it behaves exactly as before, and new chunks use the same format
        self.assertEqual([c for c, _ in store.search(self.pid, "alpha", top_k=5)], ["c2"])
        self.assertEqual(store.search(self.pid, "FDA", top_k=5), [])           # the old bug
        store.add(self.pid, ["new FDA, note"], ["c7"])
        self.assertEqual(store._versions[self.pid], 1, "an old index must not mix token formats")

        texts["c7"] = "new FDA, note"
        self.assertEqual(store.rebuild(self.pid, texts), 7)
        self.assertFalse(store.is_outdated(self.pid))
        self.assertEqual({c for c, _ in store.search(self.pid, "FDA", top_k=5)}, {"c1", "c7"})

        # the upgrade is persisted, and another process sees the new version
        other = BM25Store()
        self.assertFalse(other.is_outdated(self.pid))
        self.assertEqual(other._versions[self.pid], TOKENIZER_VERSION)
        self.assertEqual({c for c, _ in other.search(self.pid, "(FDA)", top_k=5)}, {"c1", "c7"})


class ProjectLockTests(unittest.TestCase):

    def test_lock_excludes_other_processes(self):
        """Two separate Python processes must not be inside the lock at the same time."""
        pid = f"reltest-lock-{uuid.uuid4().hex[:8]}"
        log = tempfile.NamedTemporaryFile(delete=False, suffix=".log"); log.close()
        code = textwrap.dedent(f"""
            import time
            from app.storage.locks import project_lock
            with project_lock({pid!r}):
                start = time.time(); time.sleep(1.5); end = time.time()
            open({log.name!r}, "a").write(f"{{start}} {{end}}\\n")
        """)
        procs = [subprocess.Popen([sys.executable, "-W", "ignore", "-c", code]) for _ in range(2)]
        for p in procs:
            self.assertEqual(p.wait(timeout=60), 0)
        spans = sorted(tuple(map(float, l.split())) for l in open(log.name).read().splitlines())
        os.remove(log.name)
        self.assertEqual(len(spans), 2)
        self.assertGreaterEqual(spans[1][0], spans[0][1] - 0.05, "critical sections overlapped")

    def test_lock_is_reentrant(self):
        from app.storage.locks import project_lock
        pid = f"reltest-re-{uuid.uuid4().hex[:8]}"
        with project_lock(pid):
            with project_lock(pid):
                pass

    def test_lock_releases_after_exception(self):
        from app.storage.locks import project_lock
        pid = f"reltest-ex-{uuid.uuid4().hex[:8]}"
        with self.assertRaises(ValueError):
            with project_lock(pid):
                raise ValueError("boom")
        with project_lock(pid):          # would hang/time out if it had leaked
            pass


class RebuildTests(_IsolatedIndexDir):

    def test_rebuild_upgrades_an_outdated_keyword_index(self):
        """Deleting a document on an old index must re-tokenise it, not keep the old tokens."""
        import pickle
        from rank_bm25 import BM25Okapi
        from app.storage import models
        from app.storage.bm25_store import bm25_store
        from app.storage.db import SessionLocal
        from app.storage.index_rebuild import rebuild_project_indexes
        from app.storage.vector_store import vector_store

        db = SessionLocal()
        try:
            d = models.Document(doc_id=f"{self.pid}-d", project_id=self.pid, filename="d.pdf", status="indexed")
            db.add(d); db.commit()
            texts = ["The FDA, however, disagreed.", "alpha beta", "gamma delta", "kappa lambda", "sigma tau"]
            ids = [f"{self.pid}-c{i}" for i in range(5)]
            db.add_all([models.Chunk(chunk_id=c, doc_id=d.doc_id, project_id=self.pid, page_number=1,
                                     level=3, text=t, word_count=3) for c, t in zip(ids, texts)])
            db.commit()
            vector_store.add_batch(self.pid, _unit_vectors(5), ids); vector_store.flush(self.pid)

            corpus = [t.lower().split() for t in texts]
            with open(bm25_store._store_path(self.pid), "wb") as f:       # old-format index on disk
                pickle.dump({"index": BM25Okapi(corpus), "chunk_ids": ids, "corpus": corpus}, f)
            bm25_store._versions.pop(self.pid, None); bm25_store._mtimes.pop(self.pid, None)
            self.assertTrue(bm25_store.is_outdated(self.pid))

            self.assertEqual(rebuild_project_indexes(db, self.pid), 5)
            self.assertFalse(bm25_store.is_outdated(self.pid))
            self.assertEqual([c for c, _ in bm25_store.search(self.pid, "FDA", top_k=5)], [ids[0]])
        finally:
            db.query(models.Chunk).filter_by(project_id=self.pid).delete()
            db.query(models.Document).filter_by(project_id=self.pid).delete()
            db.commit(); db.close()
            vector_store.delete_project(self.pid); bm25_store.delete_project(self.pid)

    def test_rebuild_drops_deleted_chunks_and_refreshes_positions(self):
        from app.storage import models
        from app.storage.bm25_store import bm25_store
        from app.storage.db import SessionLocal
        from app.storage.index_rebuild import rebuild_project_indexes
        from app.storage.vector_store import vector_store

        db = SessionLocal()
        try:
            docs = {}
            for name in ("keep", "gone"):
                d = models.Document(doc_id=f"{self.pid}-{name}", project_id=self.pid,
                                    filename=f"{name}.pdf", status="indexed")
                db.add(d); docs[name] = d
            db.commit()

            vecs = _unit_vectors(8)
            rows, ids = [], []
            for i in range(8):
                name = "gone" if i % 2 else "keep"
                cid = f"{self.pid}-c{i}"
                ids.append(cid)
                rows.append(models.Chunk(chunk_id=cid, doc_id=docs[name].doc_id, project_id=self.pid,
                                         page_number=1, level=3, text=f"word{i} shared", word_count=2))
            db.add_all(rows); db.commit()

            vector_store.add_batch(self.pid, vecs, ids); vector_store.flush(self.pid)
            bm25_store.add(self.pid, [f"word{i} shared" for i in range(8)], ids)

            # delete the "gone" document (chunks cascade), then rebuild
            db.delete(docs["gone"]); db.commit()

            import app.ingestion.embedder as embedder_module
            real_embedder = getattr(embedder_module, "embedder", None)
            calls = []
            class _Spy:
                DIMENSION = 384
                def embed_texts(self, texts, *a, **k):
                    calls.append(len(texts)); return _unit_vectors(len(texts))
            embedder_module.embedder = _Spy()
            try:
                n = rebuild_project_indexes(db, self.pid)
            finally:
                if real_embedder is not None:
                    embedder_module.embedder = real_embedder

            self.assertEqual(n, 4)
            self.assertEqual(calls, [], "rebuild re-embedded chunks that already had vectors")
            kept_ids = {f"{self.pid}-c{i}" for i in (0, 2, 4, 6)}
            hits = {h for h, _ in vector_store.search(self.pid, vecs[0:1], top_k=10)}
            self.assertEqual(hits, kept_ids)
            self.assertEqual({c for c, _ in bm25_store.search(self.pid, "shared", top_k=10)}, kept_ids)

            # faiss_idx in the database must match the new positions
            for row in db.query(models.Chunk).filter_by(project_id=self.pid).all():
                top = vector_store.search(self.pid, vecs[int(row.chunk_id.rsplit("c", 1)[1]):][:1], top_k=1)[0][0]
                self.assertEqual(top, row.chunk_id)
                self.assertIsNotNone(row.faiss_idx)
        finally:
            db.query(models.Chunk).filter_by(project_id=self.pid).delete()
            db.query(models.Document).filter_by(project_id=self.pid).delete()
            db.commit(); db.close()
            vector_store.delete_project(self.pid); bm25_store.delete_project(self.pid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
