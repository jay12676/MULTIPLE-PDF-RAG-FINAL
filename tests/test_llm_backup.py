"""
Tests for the backup AI model (app/reasoning/llm.py). No AI is called: both models are fakes.

Run inside the backend container:
    docker compose exec -T backend python -W ignore - < tests/test_llm_backup.py
"""
import json
import time
import unittest
import uuid
from unittest import mock

import groq
import httpx
from fastapi.testclient import TestClient

from app.reasoning import llm
from app.reasoning.llm import ModelWithBackup, backup_status, make_llm

DAILY = RuntimeError("Error code: 429 - rate_limit_exceeded on requests per day (RPD). Please try again in 14m24s.")
BUSY = RuntimeError("Error code: 429 - rate_limit_exceeded on tokens per minute (TPM). Please try again in 6s.")
DOWN = groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"))
GONE = RuntimeError("Error code: 404 - model_not_found: The model does not exist")
BAD_KEY = RuntimeError("Error code: 401 - invalid_api_key")


class _Model:
    """A fake chat model: answers `reply`, or raises `error` (before or after the first word)."""

    def __init__(self, reply="answer", error=None, fail_after_first=False):
        self.reply, self.error, self.fail_after_first, self.calls = reply, error, fail_after_first, 0

    def invoke(self, *a, **k):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply

    def stream(self, *a, **k):
        self.calls += 1
        if self.error and not self.fail_after_first:
            raise self.error
        for word in self.reply.split():
            yield word
            if self.error and self.fail_after_first:
                raise self.error


def _pair(main_error=None, backup_error=None, on_busy=True, **main_kw):
    main = _Model("main answer", main_error, **main_kw)
    backup = _Model("backup answer", backup_error)
    return ModelWithBackup(main, backup, "backup-model", on_busy=on_busy), main, backup


class _Reset(unittest.TestCase):
    """Each test starts with no switch, and uses its own Redis key (never the app's real notice)."""

    def setUp(self):
        llm._last_switch.update(at=0.0, reason="")
        patcher = mock.patch.object(llm, "BACKUP_SWITCH_KEY", f"test:backup_switch:{uuid.uuid4().hex}")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(lambda: llm._redis().delete(llm.BACKUP_SWITCH_KEY))


class InvokeTests(_Reset):
    def test_main_answers_when_it_can(self):
        model, main, backup = _pair()
        self.assertEqual(model.invoke("q"), "main answer")
        self.assertEqual(backup.calls, 0)
        self.assertFalse(backup_status()["backup_active"])

    def test_daily_limit_switches(self):
        model, _, backup = _pair(DAILY)
        self.assertEqual(model.invoke("q"), "backup answer")
        status = backup_status()
        self.assertTrue(status["backup_active"])
        self.assertEqual(status["reason"], "daily limit")

    def test_outage_and_retired_model_switch(self):
        for err, reason in ((DOWN, "unreachable"), (GONE, "model not found")):
            with self.subTest(reason=reason):
                model, _, _ = _pair(err)
                self.assertEqual(model.invoke("q"), "backup answer")
                self.assertEqual(backup_status()["reason"], reason)

    def test_busy_switches_unless_the_caller_waits_itself(self):
        model, _, _ = _pair(BUSY)
        self.assertEqual(model.invoke("q"), "backup answer")
        model, _, backup = _pair(BUSY, on_busy=False)          # e.g. the contradiction scan
        with self.assertRaises(RuntimeError):
            model.invoke("q")
        self.assertEqual(backup.calls, 0)

    def test_daily_limit_switches_even_when_busy_does_not(self):
        model, _, _ = _pair(DAILY, on_busy=False)
        self.assertEqual(model.invoke("q"), "backup answer")

    def test_other_errors_do_not_switch(self):
        for err in (BAD_KEY, ValueError("bad request")):
            with self.subTest(err=str(err)):
                model, _, backup = _pair(err)
                with self.assertRaises(type(err)):
                    model.invoke("q")
                self.assertEqual(backup.calls, 0)

    def test_both_fail_raises_the_main_error(self):
        """So the user still reads "the AI's daily limit is used up" (not the backup's error)."""
        model, _, _ = _pair(DAILY, backup_error=DOWN)
        with self.assertRaises(RuntimeError) as cm:
            model.invoke("q")
        self.assertIs(cm.exception, DAILY)


class StreamTests(_Reset):
    def test_switches_before_the_first_word(self):
        model, _, _ = _pair(DAILY)
        self.assertEqual(list(model.stream("q")), ["backup", "answer"])

    def test_never_switches_mid_answer(self):
        model, _, backup = _pair(DOWN, fail_after_first=True)
        got = []
        with self.assertRaises(groq.APIConnectionError):
            for word in model.stream("q"):
                got.append(word)
        self.assertEqual(got, ["main"])
        self.assertEqual(backup.calls, 0)

    def test_normal_stream(self):
        model, _, _ = _pair()
        self.assertEqual(list(model.stream("q")), ["main", "answer"])


class FactoryTests(unittest.TestCase):
    def test_backup_is_used_when_set(self):
        with mock.patch.object(llm.settings, "GROQ_BACKUP_MODEL", "openai/gpt-oss-20b"), \
             mock.patch.object(llm.settings, "OTHER_PROVIDER_KEY", ""):
            m = make_llm(temperature=0.3, max_tokens=100)
        self.assertIsInstance(m, ModelWithBackup)
        self.assertEqual(m.backup.model_name, "openai/gpt-oss-20b")
        self.assertEqual(m.main.model_name, llm.settings.GROQ_MODEL)
        self.assertEqual((m.main.temperature, m.main.max_tokens), (0.3, 100))
        self.assertEqual((m.backup.temperature, m.backup.max_tokens), (0.3, 100))

    def test_no_backup_when_empty_or_same(self):
        for value in ("", llm.settings.GROQ_MODEL):
            with self.subTest(value=value), mock.patch.object(llm.settings, "GROQ_BACKUP_MODEL", value), \
                    mock.patch.object(llm.settings, "OTHER_PROVIDER_KEY", ""):
                self.assertNotIsInstance(make_llm(), ModelWithBackup)

    def test_other_provider_sits_behind_both_groq_models(self):
        with mock.patch.object(llm.settings, "GROQ_BACKUP_MODEL", "openai/gpt-oss-20b"), \
             mock.patch.object(llm.settings, "OTHER_PROVIDER_KEY", "test-key"), \
             mock.patch.object(llm.settings, "OTHER_PROVIDER_URL", "https://api.example.ai/v1"), \
             mock.patch.object(llm.settings, "OTHER_PROVIDER_MODEL", "big-model"):
            m = make_llm(temperature=0.2, max_tokens=50)
        self.assertEqual(m.backup_model, "openai/gpt-oss-20b")              # main -> GROQ backup
        self.assertIsInstance(m.backup, ModelWithBackup)
        self.assertEqual(m.backup.main.model_name, "openai/gpt-oss-20b")
        other = m.backup.backup                                              # -> other provider
        self.assertEqual(type(other).__name__, "ChatOpenAI")
        self.assertEqual(other.model_name, "big-model")
        self.assertEqual(str(other.openai_api_base), "https://api.example.ai/v1")
        self.assertEqual((other.temperature, other.max_tokens), (0.2, 50))
        self.assertEqual(m.backup.backup_model, "big-model at api.example.ai")

    def test_other_provider_alone(self):
        with mock.patch.object(llm.settings, "GROQ_BACKUP_MODEL", ""), \
             mock.patch.object(llm.settings, "OTHER_PROVIDER_KEY", "test-key"):
            m = make_llm()
        self.assertEqual(type(m.backup).__name__, "ChatOpenAI")

    def test_every_feature_uses_it(self):
        from app.api.routes import brief
        from app.reasoning import (contradiction_graph, gap_graph, insights_graph, questions_graph,
                                   timeline_graph)
        from app.reasoning.nodes import (formatter_node, query_contextualizer, query_decomposer,
                                         reasoning_node)
        from app.workers import tasks
        modules = (brief, contradiction_graph, gap_graph, insights_graph, questions_graph, timeline_graph,
                   formatter_node, query_contextualizer, query_decomposer, reasoning_node, tasks)
        if llm.settings.GROQ_BACKUP_MODEL and llm.settings.GROQ_BACKUP_MODEL != llm.settings.GROQ_MODEL:
            for module in modules:
                self.assertIsInstance(module._llm, ModelWithBackup, module.__name__)
            self.assertFalse(contradiction_graph._llm.on_busy)    # it waits out per-minute limits itself
            self.assertTrue(reasoning_node._llm.on_busy)


class SharedNoticeTests(_Reset):
    """A switch in the worker must reach the API's /ai/status (they are separate processes)."""

    def test_switch_is_shared_in_redis(self):
        _pair(DAILY)[0].invoke("q")
        data = json.loads(llm._redis().get(llm.BACKUP_SWITCH_KEY))
        self.assertEqual(data["reason"], "daily limit")
        self.assertGreater(llm._redis().ttl(llm.BACKUP_SWITCH_KEY), 0)

    def test_switch_in_another_process_is_shown(self):
        llm._redis().set(llm.BACKUP_SWITCH_KEY, json.dumps({"at": time.time(), "reason": "unreachable"}))
        status = backup_status()                       # this process never switched
        self.assertTrue(status["backup_active"])
        self.assertEqual(status["reason"], "unreachable")

    def test_newest_switch_wins(self):
        llm._redis().set(llm.BACKUP_SWITCH_KEY, json.dumps({"at": time.time() - 60, "reason": "busy"}))
        llm._last_switch.update(at=time.time(), reason="daily limit")
        self.assertEqual(backup_status()["reason"], "daily limit")

    def test_old_shared_switch_is_not_shown(self):
        old = time.time() - llm.BACKUP_NOTICE_SECONDS - 5
        llm._redis().set(llm.BACKUP_SWITCH_KEY, json.dumps({"at": old, "reason": "busy"}))
        self.assertFalse(backup_status()["backup_active"])

    def test_redis_down_still_works(self):
        with mock.patch.object(llm, "_redis", side_effect=ConnectionError("down")):
            model, _, _ = _pair(DAILY)
            self.assertEqual(model.invoke("q"), "backup answer")
            self.assertEqual(backup_status()["reason"], "daily limit")


class OtherProviderTests(_Reset):
    """GROQ down or out of requests on both models: the other provider answers."""

    def _chain(self, main_error, backup_error, other_error=None):
        other = _Model("other answer", other_error)
        inner = ModelWithBackup(_Model("groq backup answer", backup_error), other, "big-model at api.example.ai")
        return ModelWithBackup(_Model("main answer", main_error), inner, "openai/gpt-oss-20b"), other

    def test_groq_down_completely(self):
        model, other = self._chain(DOWN, DOWN)
        with mock.patch.object(llm.settings, "OTHER_PROVIDER_KEY", "k"), \
             mock.patch.object(llm.settings, "OTHER_PROVIDER_URL", "https://api.example.ai/v1"), \
             mock.patch.object(llm.settings, "OTHER_PROVIDER_MODEL", "big-model"):
            self.assertEqual(model.invoke("q"), "other answer")
            self.assertEqual(list(self._chain(DOWN, DOWN)[0].stream("q")), ["other", "answer"])
            status = backup_status()
        self.assertTrue(status["other_provider_active"])
        self.assertEqual(status["answering_model"], "big-model at api.example.ai")

    def test_both_groq_models_out_of_requests(self):
        model, _ = self._chain(DAILY, DAILY)
        self.assertEqual(model.invoke("q"), "other answer")

    def test_groq_backup_answers_first(self):
        model, other = self._chain(DAILY, None)
        self.assertEqual(model.invoke("q"), "groq backup answer")
        self.assertEqual(other.calls, 0)
        self.assertFalse(backup_status()["other_provider_active"])

    def test_everything_fails_raises_the_main_error(self):
        model, _ = self._chain(DAILY, DOWN, other_error=RuntimeError("401 other provider refused"))
        with self.assertRaises(RuntimeError) as cm:
            model.invoke("q")
        self.assertIs(cm.exception, DAILY)               # the user still reads "daily limit used up"

    def test_refused_groq_key_does_not_switch(self):
        model, other = self._chain(BAD_KEY, None)
        with self.assertRaises(RuntimeError):
            model.invoke("q")
        self.assertEqual(other.calls, 0)

    def test_off_without_a_key(self):
        with mock.patch.object(llm.settings, "OTHER_PROVIDER_KEY", ""):
            self.assertFalse(llm.other_provider_on())
            self.assertIsNone(backup_status()["other_provider"])


class FeatureTests(_Reset):
    def test_smart_questions_keep_working_on_the_backup(self):
        from app.reasoning import questions_graph as g
        reply = mock.Mock(content='["Why A?", "How B?"]')
        model = ModelWithBackup(_Model(error=DAILY), _Model(reply=reply), "backup-model")
        with mock.patch.object(g, "_llm", model):
            out = g.generate_questions({"project_id": "p", "doc_ids": [], "topic": "", "context": "text",
                                        "questions": []})
        self.assertEqual([q["question"] for q in out["questions"]], ["Why A?", "How B?"])

    def test_status_endpoint(self):
        from app.main import app
        client = TestClient(app)
        self.assertFalse(client.get("/ai/status").json()["backup_active"])
        _pair(DAILY)[0].invoke("q")
        body = client.get("/ai/status").json()
        self.assertTrue(body["backup_active"])
        self.assertEqual(body["reason"], "daily limit")


if __name__ == "__main__":
    unittest.main(verbosity=1)
