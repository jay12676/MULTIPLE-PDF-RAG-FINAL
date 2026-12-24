"""
Tests for "ask about chosen documents" and duplicate-upload detection.

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_doc_scope.py
(also works as: python -m unittest tests.test_doc_scope)

Every test uses a throwaway project id / temp folder and cleans up after itself.
"""
import io
import os
import shutil
import sqlite3
import tempfile
import unittest
import uuid
from unittest import mock

import numpy as np

from app.config import settings


def _unit_vectors(n, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, 384)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class _TempIndexDir(unittest.TestCase):
    def setUp(self):
        self._orig = settings.INDEX_DIR
        self._tmp = tempfile.mkdtemp(prefix="scopetest-")
        settings.INDEX_DIR = self._tmp
        self.pid = f"scope-{uuid.uuid4().hex[:8]}"

    def tearDown(self):
        settings.INDEX_DIR = self._orig
        shutil.rmtree(self._tmp, ignore_errors=True)


class VectorSubsetTests(_TempIndexDir):
    def _filled(self, n=60):
        from app.storage.vector_store import VectorStore
        store = VectorStore()
        vecs = _unit_vectors(n)
        ids = [f"c{i}" for i in range(n)]
        store.add_batch(self.pid, vecs, ids); store.flush(self.pid)
        return store, vecs, ids

    def test_only_allowed_ids_come_back(self):
        store, vecs, ids = self._filled()
        allowed = {f"c{i}" for i in range(40, 50)}
        hits = store.search(self.pid, vecs[3:4], top_k=30, allowed_ids=allowed)
        self.assertTrue(hits)
        self.assertTrue({h[0] for h in hits} <= allowed)

    def test_exact_match_inside_subset_is_first(self):
        store, vecs, ids = self._filled()
        allowed = {f"c{i}" for i in range(20, 30)}
        self.assertEqual(store.search(self.pid, vecs[25:26], top_k=3, allowed_ids=allowed)[0][0], "c25")

    def test_selector_path_matches_brute_force(self):
        store, vecs, ids = self._filled()
        allowed = {f"c{i}" for i in range(10, 40)}
        brute = [h[0] for h in store.search(self.pid, vecs[12:13], top_k=5, allowed_ids=allowed)]
        store.BRUTE_FORCE_MAX = 0
        try:
            fast = [h[0] for h in store.search(self.pid, vecs[12:13], top_k=5, allowed_ids=allowed)]
        finally:
            del store.BRUTE_FORCE_MAX
        self.assertTrue(set(fast) <= allowed)
        self.assertEqual(fast[0], brute[0])

    def test_empty_or_unknown_allowed_set_finds_nothing(self):
        store, vecs, ids = self._filled()
        self.assertEqual(store.search(self.pid, vecs[:1], top_k=5, allowed_ids=set()), [])
        self.assertEqual(store.search(self.pid, vecs[:1], top_k=5, allowed_ids={"nope"}), [])

    def test_none_searches_everything(self):
        store, vecs, ids = self._filled()
        self.assertEqual(len(store.search(self.pid, vecs[:1], top_k=10)), 10)


class Bm25SubsetTests(_TempIndexDir):
    def test_keyword_search_respects_allowed_ids(self):
        from app.storage.bm25_store import BM25Store
        s = BM25Store()
        s.add(self.pid, ["banking fraud graph detection", "causal inference markov", "fraud ring banking"],
              ["a", "b", "c"])
        all_hits = [h[0] for h in s.search(self.pid, "banking fraud", top_k=5)]
        self.assertIn("a", all_hits)
        only_c = [h[0] for h in s.search(self.pid, "banking fraud", top_k=5, allowed_ids={"c"})]
        self.assertEqual(only_c, ["c"])
        self.assertEqual(s.search(self.pid, "banking fraud", top_k=5, allowed_ids=set()), [])


class HybridTests(unittest.TestCase):
    def test_allowed_ids_reach_both_searches(self):
        from app.retrieval import hybrid_search as hs
        with mock.patch.object(hs.embedder, "embed_query", return_value=np.zeros((1, 384), dtype=np.float32)), \
             mock.patch.object(hs.vector_store, "search", return_value=[("a", 0.1)]) as vs, \
             mock.patch.object(hs.bm25_store, "search", return_value=[("a", 1.0)]) as bm:
            hs.hybrid_search("p", "q", allowed_ids={"a"})
        self.assertEqual(vs.call_args.kwargs["allowed_ids"], {"a"})
        self.assertEqual(bm.call_args.kwargs["allowed_ids"], {"a"})


class _DbCase(unittest.TestCase):
    """Creates throwaway documents/chunks in the real DB and removes them afterwards."""

    def setUp(self):
        from app.storage.db import SessionLocal
        from app.storage import models
        self.models, self.SessionLocal = models, SessionLocal
        self.pid = f"scope-{uuid.uuid4().hex[:8]}"
        self.other = f"scope-{uuid.uuid4().hex[:8]}"

    def tearDown(self):
        db = self.SessionLocal()
        for pid in (self.pid, self.other):
            db.query(self.models.Chunk).filter_by(project_id=pid).delete()
            db.query(self.models.Document).filter_by(project_id=pid).delete()
        db.commit(); db.close()

    def make_doc(self, name, status="indexed", project=None, chash=None, chunks=2, path=None):
        db = self.SessionLocal()
        d = self.models.Document(doc_id=str(uuid.uuid4()), project_id=project or self.pid, filename=name,
                                 status=status, content_hash=chash, file_path=path)
        db.add(d); db.flush()
        cids = []
        for i in range(chunks):
            c = self.models.Chunk(chunk_id=str(uuid.uuid4()), doc_id=d.doc_id, project_id=d.project_id,
                                  page_number=1, level=3, word_count=60,
                                  text=f"{name} passage {i}: " + "the system measures the observed rate of events in each period carefully. " * 6)
            db.add(c); cids.append(c.chunk_id)
        db.commit(); doc_id = d.doc_id; db.close()
        return doc_id, cids


class ResolveScopeTests(_DbCase):
    def test_none_when_nothing_chosen(self):
        from app.retrieval.scope import resolve_scope
        self.assertIsNone(resolve_scope(self.pid, None))
        self.assertIsNone(resolve_scope(self.pid, []))

    def test_returns_chunks_of_chosen_docs_only(self):
        from app.retrieval.scope import resolve_scope
        a, ca = self.make_doc("a.pdf"); b, cb = self.make_doc("b.pdf")
        s = resolve_scope(self.pid, [a])
        self.assertEqual(s.chunk_ids, set(ca)); self.assertEqual(s.names, ["a.pdf"])

    def test_ignores_other_project_unindexed_and_unknown(self):
        from app.retrieval.scope import resolve_scope
        other, _ = self.make_doc("o.pdf", project=self.other)
        q, _ = self.make_doc("q.pdf", status="queued")
        s = resolve_scope(self.pid, [other, q, "ghost"])
        self.assertEqual(s.chunk_ids, set()); self.assertEqual(s.doc_ids, [])


class RetrieverTests(unittest.TestCase):
    def _chunk(self, cid, text):
        from app.retrieval.context_assembler import RetrievedChunk
        return RetrievedChunk(cid, "d", "f.pdf", "t", 1, "main", text, 1.0)

    def test_dedupe_keeps_first_of_identical_text(self):
        from app.reasoning.nodes.retriever_node import _dedupe_by_text
        out = _dedupe_by_text([self._chunk("1", "Hello  World"), self._chunk("2", "hello world\n"),
                               self._chunk("3", "other")])
        self.assertEqual([c.chunk_id for c in out], ["1", "3"])

    def test_subq_passes_allowed_ids(self):
        from app.reasoning.nodes import retriever_node as rn
        with mock.patch.object(rn, "hybrid_search", return_value=[]) as hs, \
             mock.patch.object(rn, "assemble_context", return_value=[]):
            rn._retrieve_for_subq("p", "q", {"x"})
        self.assertEqual(hs.call_args.kwargs["allowed_ids"], {"x"})

    def test_node_reports_scope_names_and_filters(self):
        from app.reasoning.nodes import retriever_node as rn
        from app.retrieval.scope import Scope
        with mock.patch.object(rn, "resolve_scope", return_value=Scope(["d"], ["deck.pdf"], {"c1"})), \
             mock.patch.object(rn, "_retrieve_for_subq", return_value=[self._chunk("c1", "t")]) as r:
            out = rn.retriever_node({"project_id": "p", "sub_questions": ["q"], "doc_ids": ["d"]})
        self.assertEqual(out["scope_names"], ["deck.pdf"])
        self.assertEqual(r.call_args.args[2], {"c1"})

    def test_prompt_mentions_scope(self):
        from app.reasoning.nodes.reasoning_node import build_messages
        base = {"user_query": "What differs?", "aggregated_evidence": "ev", "conversation_history": []}
        with_scope = build_messages({**base, "scope_names": ["A.pdf", "B.pdf"]})[-1]["content"]
        without = build_messages({**base, "scope_names": []})[-1]["content"]
        self.assertIn("A.pdf, B.pdf", with_scope)
        self.assertNotIn("chose to ask", without)


class PageQuestionTests(_DbCase):
    """'What does the chart on page 3 show?': that page's own passages come first."""

    def _doc_with_pages(self, name, pages, project=None):
        db = self.SessionLocal()
        d = self.models.Document(doc_id=str(uuid.uuid4()), project_id=project or self.pid,
                                 filename=name, status="indexed")
        db.add(d); db.flush()
        ids = {}
        for p in pages:
            c = self.models.Chunk(chunk_id=str(uuid.uuid4()), doc_id=d.doc_id, project_id=d.project_id,
                                  page_number=p, level=3, word_count=40, section="main",
                                  text=f"{name} page {p}: a bar chart of yearly rainfall in three regions, "
                                       f"with the totals for each decade shown as bars. " * 2)
            db.add(c); ids[p] = c.chunk_id
        db.commit(); doc_id = d.doc_id; db.close()
        return doc_id, ids

    def _ask(self, question, doc_ids=(), found=()):
        from app.reasoning.nodes import retriever_node as rn
        with mock.patch.object(rn, "_retrieve_for_subq", return_value=list(found)):
            return rn.retriever_node({"project_id": self.pid, "sub_questions": [question],
                                      "doc_ids": list(doc_ids), "standalone_query": question})

    def test_page_numbers_in_a_question(self):
        from app.reasoning.nodes.retriever_node import pages_in_question
        cases = {"What does the chart on page 20 show?": [20], "Explain slide 12": [12],
                 "see pages 3-5": [3, 4, 5], "pages 3 and 7": [3, 7], "the table on p. 14": [14],
                 "Page 2 of the paper": [2], "pages 1-300": [], "What does figure 3 say?": [],
                 "What is the page rank algorithm?": [], "": []}
        for q, want in cases.items():
            with self.subTest(q=q):
                self.assertEqual(pages_in_question(q), want)

    def test_named_page_comes_first(self):
        from app.retrieval.context_assembler import assemble_context
        doc, ids = self._doc_with_pages("deck.pdf", [1, 2, 3])
        found = assemble_context([(ids[1], 1.0), (ids[2], 0.9)])       # search alone: pages 1, 2
        # a topic ("rainfall") besides the page: the normal search keeps its place behind the page
        out = self._ask("What does the rainfall chart on page 3 show?", [doc], found)
        pages = [c.page_number for c in out["retrieved_chunks"]]
        self.assertEqual(pages[0], 3)
        self.assertEqual(sorted(pages), [1, 2, 3])                       # the rest is kept behind it

    def test_only_inside_the_chosen_pdfs(self):
        chosen, _ = self._doc_with_pages("chosen.pdf", [3])
        self._doc_with_pages("other.pdf", [3])
        out = self._ask("Explain slide 3", [chosen])
        self.assertEqual([c.filename for c in out["retrieved_chunks"]], ["chosen.pdf"])

    def test_no_page_named_leaves_search_alone(self):
        from app.retrieval.context_assembler import assemble_context
        doc, ids = self._doc_with_pages("deck.pdf", [1, 2, 3])
        found = assemble_context([(ids[1], 1.0)])
        out = self._ask("What does the rainfall chart show?", [doc], found)
        self.assertEqual([c.page_number for c in out["retrieved_chunks"]], [1])

    def test_page_without_passages_changes_nothing(self):
        from app.retrieval.context_assembler import assemble_context
        doc, ids = self._doc_with_pages("deck.pdf", [1, 2])
        found = assemble_context([(ids[2], 1.0)])
        out = self._ask("What is on page 20?", [doc], found)             # e.g. a title-only slide
        self.assertEqual([c.page_number for c in out["retrieved_chunks"]], [2])


class UploadDedupeTests(_DbCase):
    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient
        from app.main import app
        self.client = TestClient(app)
        self._upload_dir = tempfile.mkdtemp(prefix="uptest-")
        self._orig_dir = settings.UPLOAD_DIR
        settings.UPLOAD_DIR = self._upload_dir
        patcher = mock.patch("app.api.routes.upload.ingest_pdf.delay",
                             side_effect=lambda *a, **k: mock.Mock(id=str(uuid.uuid4())))
        self.delay = patcher.start(); self.addCleanup(patcher.stop)

    def tearDown(self):
        settings.UPLOAD_DIR = self._orig_dir
        shutil.rmtree(self._upload_dir, ignore_errors=True)
        super().tearDown()

    def post(self, files, project=None):
        return self.client.post("/upload", data={"project_id": project or self.pid},
                                files=[("files", (n, io.BytesIO(b), "application/pdf")) for n, b in files])

    def rows(self, project=None):
        db = self.SessionLocal()
        n = db.query(self.models.Document).filter_by(project_id=project or self.pid).count()
        db.close(); return n

    def test_same_bytes_other_name_is_skipped(self):
        r1 = self.post([("a.pdf", b"%PDF-one")]).json()
        r2 = self.post([("a (1).pdf", b"%PDF-one")]).json()
        self.assertEqual(len(r1["accepted"]), 1)
        self.assertEqual(r2["accepted"], [])
        self.assertEqual(r2["duplicates"][0]["duplicate_of"], "a.pdf")
        self.assertEqual(self.rows(), 1); self.assertEqual(self.delay.call_count, 1)
        self.assertEqual(len(os.listdir(self._upload_dir)), 1)

    def test_same_name_different_content_is_accepted(self):
        self.post([("a.pdf", b"%PDF-one")])
        r = self.post([("a.pdf", b"%PDF-two")]).json()
        self.assertEqual(len(r["accepted"]), 1); self.assertEqual(self.rows(), 2)

    def test_same_content_in_another_project_is_accepted(self):
        self.post([("a.pdf", b"%PDF-one")])
        r = self.post([("a.pdf", b"%PDF-one")], project=self.other).json()
        self.assertEqual(len(r["accepted"]), 1)

    def test_failed_earlier_upload_does_not_block_retry(self):
        self.post([("a.pdf", b"%PDF-one")])
        db = self.SessionLocal()
        db.query(self.models.Document).filter_by(project_id=self.pid).update({"status": "failed"})
        db.commit(); db.close()
        self.assertEqual(len(self.post([("a.pdf", b"%PDF-one")]).json()["accepted"]), 1)

    def test_two_identical_files_in_one_request(self):
        r = self.post([("x.pdf", b"%PDF-same"), ("y.pdf", b"%PDF-same")]).json()
        self.assertEqual(len(r["accepted"]), 1); self.assertEqual(len(r["duplicates"]), 1)

    def test_non_pdf_next_to_duplicate_is_not_an_error(self):
        self.post([("a.pdf", b"%PDF-one")])
        resp = self.client.post("/upload", data={"project_id": self.pid}, files=[
            ("files", ("a2.pdf", io.BytesIO(b"%PDF-one"), "application/pdf")),
            ("files", ("n.zip", io.BytesIO(b"PK"), "application/zip"))])
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["rejected"], ["n.zip"])

    def test_list_documents_marks_the_copy(self):
        a, _ = self.make_doc("first.pdf", chash="h1")
        b, _ = self.make_doc("second.pdf", chash="h1")
        docs = {d["doc_id"]: d for d in self.client.get("/documents", params={"project_id": self.pid}).json()}
        self.assertIsNone(docs[a]["duplicate_of"])
        self.assertEqual(docs[b]["duplicate_of"], "first.pdf")


class MigrationTests(_DbCase):
    def test_add_missing_columns_on_old_table_and_idempotent(self):
        from sqlalchemy import create_engine, inspect
        from app.storage.db import add_missing_columns
        path = os.path.join(tempfile.mkdtemp(prefix="mig-"), "old.db")
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE documents (doc_id VARCHAR PRIMARY KEY, filename VARCHAR)")
        con.execute("INSERT INTO documents VALUES ('1','a.pdf')"); con.commit(); con.close()
        eng = create_engine(f"sqlite:///{path}")
        add_missing_columns(eng); add_missing_columns(eng)
        cols = {c["name"] for c in inspect(eng).get_columns("documents")}
        self.assertIn("content_hash", cols)
        eng.dispose(); shutil.rmtree(os.path.dirname(path), ignore_errors=True)

    def test_backfill_fingerprints_existing_files(self):
        from app.main import _backfill_content_hashes
        from app.storage.file_hash import sha256_bytes
        tmp = tempfile.mkdtemp(prefix="bf-"); p = os.path.join(tmp, "x.pdf")
        open(p, "wb").write(b"%PDF-bf")
        doc, _ = self.make_doc("x.pdf", path=p)
        _backfill_content_hashes()
        db = self.SessionLocal()
        h = db.query(self.models.Document).get(doc).content_hash; db.close()
        shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(h, sha256_bytes(b"%PDF-bf"))


class ContradictionLoadTests(_DbCase):
    def test_identical_copy_is_not_compared_with_itself(self):
        from app.reasoning import contradiction_graph as cg
        self.make_doc("one.pdf", chash="same", chunks=3)
        self.make_doc("copy.pdf", chash="same", chunks=3)
        self.make_doc("two.pdf", chash="diff", chunks=3)
        out = cg.load_chunks({"project_id": self.pid})
        names = {v["filename"] for v in out["doc_chunks"].values()}
        self.assertEqual(names, {"one.pdf", "two.pdf"})


if __name__ == "__main__":
    unittest.main(argv=["x"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
