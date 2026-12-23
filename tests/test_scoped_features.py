"""
Tests for "Use these PDFs" across the other tabs (contradictions, gaps, questions,
insights, timeline, brief).

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_scoped_features.py
"""
import unittest
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from app.main import app
from app.storage.db import SessionLocal
from app.storage import models
from app.retrieval.scope import scoped_documents, with_copies


class _DbCase(unittest.TestCase):
    def setUp(self):
        self.pid = f"sfeat-{uuid.uuid4().hex[:8]}"
        self.client = TestClient(app)
        self.t0 = datetime.utcnow()

    def tearDown(self):
        db = SessionLocal()
        db.query(models.Contradiction).filter_by(project_id=self.pid).delete()
        for model in (models.KnowledgeGap, models.SmartQuestion, models.Insight):
            db.query(model).filter_by(project_id=self.pid).delete()
        db.query(models.Document).filter_by(project_id=self.pid).delete()
        db.commit(); db.close()

    def doc(self, name, chash=None, status="indexed", minutes=0):
        db = SessionLocal()
        d = models.Document(doc_id=str(uuid.uuid4()), project_id=self.pid, filename=name, status=status,
                            content_hash=chash, upload_date=self.t0 + timedelta(minutes=minutes))
        db.add(d); db.commit(); i = d.doc_id; db.close()
        return i


class ScopeHelperTests(_DbCase):
    def test_scoped_documents(self):
        a = self.doc("a.pdf", "h1", minutes=0)
        a2 = self.doc("a (1).pdf", "h1", minutes=1)          # identical copy
        b = self.doc("b.pdf", "h2", minutes=2)
        self.doc("c.pdf", "h3", status="processing", minutes=3)
        db = SessionLocal()
        try:
            self.assertEqual([d.filename for d in scoped_documents(db, self.pid)], ["a.pdf", "b.pdf"])
            self.assertEqual([d.filename for d in scoped_documents(db, self.pid, [b])], ["b.pdf"])
            self.assertEqual([d.filename for d in scoped_documents(db, self.pid, [a2, b])], ["a (1).pdf", "b.pdf"])
            self.assertEqual(with_copies(db, self.pid, [a2]), {a, a2})
            self.assertEqual(with_copies(db, self.pid, ["ghost"]), set())
        finally:
            db.close()


class ContradictionFilterTests(_DbCase):
    def test_only_pairs_inside_the_choice(self):
        a, a2, b, c = (self.doc("a.pdf", "h1"), self.doc("a (1).pdf", "h1", minutes=1),
                       self.doc("b.pdf", "h2"), self.doc("c.pdf", "h3"))
        db = SessionLocal()
        for d1, d2, topic in ((a, b, "a-b"), (b, c, "b-c"), (a, c, "a-c")):
            db.add(models.Contradiction(project_id=self.pid, topic=topic, doc_id_1=d1, doc_id_2=d2,
                                        text_1="x", text_2="y", explanation="e", confidence=0.9))
        db.commit(); db.close()
        get = lambda ids=None: sorted(r["topic"] for r in self.client.get(
            "/contradictions", params={"project_id": self.pid, **({"doc_ids": ids} if ids else {})}).json())
        self.assertEqual(get(), ["a-b", "a-c", "b-c"])
        self.assertEqual(get([a, b]), ["a-b"])
        self.assertEqual(get([a2, b]), ["a-b"])            # the copy stands for the original
        self.assertEqual(get([c]), [])


class ScopedRunTests(_DbCase):
    def _saved(self, model):
        db = SessionLocal(); n = db.query(model).filter_by(project_id=self.pid).count(); db.close()
        return n

    def test_gaps_on_chosen_pdfs_are_returned_not_saved(self):
        from app.api.routes import gaps
        db = SessionLocal()
        db.add(models.KnowledgeGap(project_id=self.pid, topic="all-pdf gap", description="kept"))
        db.commit(); db.close()
        fake = mock.Mock(side_effect=lambda st: {**st, "gaps": [{"topic": "T", "description": "D"}]})
        with mock.patch.object(gaps.gap_chain, "invoke", fake):
            out = self.client.post("/gaps/run", params={"project_id": self.pid, "doc_ids": ["d1", "d2"]}).json()
        self.assertEqual(fake.call_args.args[0]["doc_ids"], ["d1", "d2"])
        self.assertEqual([(g["topic"], g["description"]) for g in out], [("T", "D")])
        self.assertEqual(self.client.get("/gaps", params={"project_id": self.pid}).json()[0]["topic"], "all-pdf gap")

    def test_gaps_without_choice_use_saved_results(self):
        from app.api.routes import gaps
        with mock.patch.object(gaps.gap_chain, "invoke", return_value={}) as inv:
            self.client.post("/gaps/run", params={"project_id": self.pid})
        self.assertEqual(inv.call_args.args[0]["doc_ids"], [])

    def test_save_nodes_skip_a_chosen_run(self):
        from app.reasoning import gap_graph, questions_graph, insights_graph
        gap_graph.save_gaps({"project_id": self.pid, "doc_ids": ["x"], "gaps": [{"topic": "t"}]})
        questions_graph.save_questions({"project_id": self.pid, "doc_ids": ["x"], "questions": [{"question": "q"}]})
        insights_graph.save_insights({"project_id": self.pid, "doc_ids": ["x"], "doc_map": {}, "insights": [{"title": "i"}]})
        self.assertEqual((self._saved(models.KnowledgeGap), self._saved(models.SmartQuestion),
                          self._saved(models.Insight)), (0, 0, 0))
        gap_graph.save_gaps({"project_id": self.pid, "doc_ids": [], "gaps": [{"topic": "t"}]})
        self.assertEqual(self._saved(models.KnowledgeGap), 1)

    def test_questions_and_insights_on_chosen_pdfs(self):
        from app.api.routes import questions, insights
        with mock.patch.object(questions.questions_chain, "invoke",
                               side_effect=lambda st: {**st, "questions": [{"question": "Why?", "category": "causal"},
                                                                         {"question": "", "category": "x"}]}):
            qs = self.client.post("/questions/run", params={"project_id": self.pid, "doc_ids": ["d1"]}).json()
        self.assertEqual([q["question"] for q in qs], ["Why?"])
        with mock.patch.object(insights.insights_chain, "invoke",
                               side_effect=lambda st: {**st, "doc_map": {"d1": "a.pdf"},
                                                       "insights": [{"insight_type": "trend", "title": "T",
                                                                     "description": "D",
                                                                     "supporting_docs": ["a.pdf", "other.pdf"]}]}):
            ins = self.client.post("/insights/run", params={"project_id": self.pid, "doc_ids": ["d1"]}).json()
        self.assertEqual(ins[0]["supporting_docs"], ["a.pdf"])
        self.assertEqual(self._saved(models.SmartQuestion) + self._saved(models.Insight), 0)

    def test_timeline_and_brief_pass_the_choice(self):
        from app.api.routes import timeline, brief
        with mock.patch.object(timeline.timeline_chain, "invoke", return_value={"timeline": []}) as inv:
            self.client.post("/timeline", params={"project_id": self.pid, "doc_ids": ["d1", "d2"]})
        self.assertEqual(inv.call_args.args[0]["doc_ids"], ["d1", "d2"])
        a, b = self.doc("a.pdf", "h1"), self.doc("b.pdf", "h2")
        with mock.patch.object(brief, "_llm") as llm:
            llm.invoke.return_value = SimpleNamespace(content="Brief.")
            self.client.post("/brief", params={"project_id": self.pid, "doc_ids": [b]})
        prompt = llm.invoke.call_args.args[0]
        self.assertIn("b.pdf", prompt); self.assertNotIn("a.pdf", prompt)

    def test_graph_loaders_read_only_chosen_documents(self):
        from app.reasoning import gap_graph, timeline_graph
        a, b = self.doc("a.pdf", "h1"), self.doc("b.pdf", "h2")
        db = SessionLocal()
        for d in (a, b):
            db.add(models.Chunk(chunk_id=str(uuid.uuid4()), doc_id=d, project_id=self.pid, page_number=1,
                                level=3, text=f"text of {d} " * 20))
        db.commit(); db.close()
        out = gap_graph.summarise_docs({"project_id": self.pid, "doc_ids": [a]})
        self.assertEqual([s["filename"] for s in out["doc_summaries"]], ["a.pdf"])
        out = timeline_graph.extract_dates_and_claims({"project_id": self.pid, "doc_ids": [b]})
        self.assertEqual([d["filename"] for d in out["doc_texts"]], ["b.pdf"])
        db = SessionLocal(); db.query(models.Chunk).filter_by(project_id=self.pid).delete(); db.commit(); db.close()


if __name__ == "__main__":
    unittest.main(argv=["x"], verbosity=1)  # exits non-zero when a test fails (CI relies on it)
