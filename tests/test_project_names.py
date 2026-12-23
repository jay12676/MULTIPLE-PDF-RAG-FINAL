"""
Tests for safe project names (a name must never point outside data/indexes/).

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_project_names.py
"""
import io
import os
import shutil
import tempfile
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.storage.project_names import (InvalidProjectId, check_project_id, is_valid_project_id,
                                       project_index_dir)

BAD = ["../x", "../../etc", "a/b", "a\\b", "/abs", "..", ".", "", " ", "-start", "_start",
       "name with space", "x" * 65, "pro;ject", "proj\x00ect", "C:", "ünïcode"]
GOOD = ["default_project", "project-7e2a20", "My-Internship", "a", "A1_b-2", "x" * 64]


class RuleTests(unittest.TestCase):
    def test_rule(self):
        for name in GOOD:
            self.assertTrue(is_valid_project_id(name), name)
        for name in BAD:
            self.assertFalse(is_valid_project_id(name), repr(name))
        self.assertFalse(is_valid_project_id(None))
        with self.assertRaises(InvalidProjectId):
            check_project_id("../x")


class StorePathTests(unittest.TestCase):
    def setUp(self):
        self._orig = settings.INDEX_DIR
        self.tmp = tempfile.mkdtemp(prefix="pnames-")
        settings.INDEX_DIR = os.path.join(self.tmp, "indexes")
        os.makedirs(settings.INDEX_DIR)

    def tearDown(self):
        settings.INDEX_DIR = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_dir_stays_inside_the_index_folder(self):
        path = project_index_dir("good-one")
        self.assertEqual(os.path.dirname(path), os.path.realpath(settings.INDEX_DIR))
        for name in ("../x", "../../etc", "a/b"):
            with self.assertRaises(InvalidProjectId):
                project_index_dir(name)

    def test_stores_refuse_bad_names_and_write_nothing_outside(self):
        from app.storage.vector_store import VectorStore
        from app.storage.bm25_store import BM25Store
        import numpy as np
        vs, bm = VectorStore(), BM25Store()
        with self.assertRaises(InvalidProjectId):
            vs.add_batch("../escape", np.zeros((1, 384), dtype=np.float32), ["c1"])
        with self.assertRaises(InvalidProjectId):
            bm.add("../escape", ["some words here"], ["c1"])
        with self.assertRaises(InvalidProjectId):
            vs.delete_project("../../x")
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "escape")))
        self.assertEqual(os.listdir(self.tmp), ["indexes"])
        # a good name still works
        vs.add_batch("fine", np.ones((1, 384), dtype=np.float32), ["c1"]); vs.flush("fine")
        self.assertTrue(os.path.isdir(os.path.join(settings.INDEX_DIR, "fine")))


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_query_parameter_routes_refuse_bad_names(self):
        for method, url in (("get", "/documents"), ("get", "/contradictions"), ("post", "/gaps/run"),
                            ("post", "/timeline"), ("get", "/chats"), ("post", "/brief")):
            r = getattr(self.client, method)(url, params={"project_id": "../../x"})
            self.assertEqual(r.status_code, 400, url)
            self.assertIn("Invalid project name", r.json()["detail"])

    def test_good_names_still_work(self):
        self.assertEqual(self.client.get("/documents", params={"project_id": "default_project"}).status_code, 200)
        self.assertEqual(self.client.get("/chats", params={"project_id": "project-7e2a20"}).status_code, 200)

    def test_upload_refuses_bad_name_and_saves_nothing(self):
        updir = tempfile.mkdtemp(prefix="pnup-")
        orig, settings.UPLOAD_DIR = settings.UPLOAD_DIR, updir
        try:
            with mock.patch("app.api.routes.upload.ingest_pdf.delay") as delay:
                r = self.client.post("/upload", data={"project_id": "../x"},
                                     files=[("files", ("a.pdf", io.BytesIO(b"%PDF-1"), "application/pdf"))])
            self.assertEqual(r.status_code, 400)
            delay.assert_not_called()
            self.assertEqual(os.listdir(updir), [])
        finally:
            settings.UPLOAD_DIR = orig
            shutil.rmtree(updir, ignore_errors=True)

    def test_question_refuses_bad_name(self):
        r = self.client.post("/query", json={"question": "hi", "project_id": "../x", "session_id": "s"})
        self.assertEqual(r.status_code, 422)

    def test_store_error_becomes_400_not_500(self):
        from app.api.routes import documents
        with mock.patch.object(documents, "SessionLocal", side_effect=InvalidProjectId("Invalid project name: x")):
            r = self.client.get("/documents", params={"project_id": "ok"})
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main(argv=["x"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
