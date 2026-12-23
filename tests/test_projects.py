"""
Tests for GET /projects (the sidebar's project dropdown).

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_projects.py
"""
import unittest
import uuid
from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from app.main import app
from app.memory import chat_store
from app.storage.db import SessionLocal
from app.storage import models


class ProjectListTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.docs_only = f"ptest-{uuid.uuid4().hex[:8]}"
        self.chats_only = f"ptest-{uuid.uuid4().hex[:8]}"
        self.sessions = []

    def tearDown(self):
        db = SessionLocal()
        db.query(models.Document).filter(models.Document.project_id.like("ptest-%")).delete(synchronize_session=False)
        db.commit(); db.close()
        for s in self.sessions:
            chat_store.delete_chat(s)

    def _doc(self, project, status, when):
        db = SessionLocal()
        db.add(models.Document(doc_id=str(uuid.uuid4()), project_id=project, filename="x.pdf",
                               status=status, upload_date=when))
        db.commit(); db.close()

    def _mine(self):
        return {p["project_id"]: p for p in self.client.get("/projects").json()
                if p["project_id"].startswith("ptest-")}

    def test_counts_and_order(self):
        future = datetime.utcnow() + timedelta(days=3650)       # keep the test rows at the top
        self._doc(self.docs_only, "indexed", future)
        self._doc(self.docs_only, "indexed", future)
        self._doc(self.docs_only, "failed", future)
        s = f"ptest-sess-{uuid.uuid4().hex[:6]}"; self.sessions.append(s)
        chat_store.save_turn(self.chats_only, s, "q", "a")

        mine = self._mine()
        self.assertEqual((mine[self.docs_only]["documents"], mine[self.docs_only]["indexed"],
                          mine[self.docs_only]["chats"]), (3, 2, 0))
        self.assertEqual((mine[self.chats_only]["documents"], mine[self.chats_only]["chats"]), (0, 1))

        listed = [p["project_id"] for p in self.client.get("/projects").json()]
        self.assertLess(listed.index(self.docs_only), listed.index(self.chats_only))   # newest first

    def test_old_project_is_listed(self):
        # Self-contained (a fresh CI machine has no real projects): an old project still shows up
        self._doc(self.docs_only, "indexed", datetime(2020, 1, 1))
        ids = [p["project_id"] for p in self.client.get("/projects").json()]
        self.assertIn(self.docs_only, ids)


if __name__ == "__main__":
    unittest.main(argv=["x"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
