import json
import os

import requests

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


def _safe_json(resp, default=None):
    """Parse a JSON body; never raise (error pages / empty bodies are common)."""
    try:
        return resp.json()
    except Exception:
        return default if default is not None else {}


def _error_detail(resp) -> str:
    body = _safe_json(resp, {})
    if isinstance(body, dict) and body.get("detail"):
        return str(body["detail"])
    return f"HTTP {resp.status_code}"


def _with_docs(params: dict, doc_ids=None) -> dict:
    """Add the chosen documents to query parameters (sent as repeated doc_ids=...)."""
    if doc_ids:
        params = {**params, "doc_ids": list(doc_ids)}
    return params


class APIClient:
    def __init__(self, base_url: str = BACKEND_URL):
        self.base_url = base_url
        self.last_timeline_error = ""

    # ── Upload ──────────────────────────────────────────────────────────

    def upload_pdfs(self, files: list, project_id: str) -> dict:
        file_tuples = [
            ("files", (f.name, f.getvalue(), "application/pdf"))
            for f in files
        ]
        try:
            resp = requests.post(
                f"{self.base_url}/upload",
                files=file_tuples,
                data={"project_id": project_id},
                timeout=120,
            )
        except requests.RequestException as e:
            return {"accepted": [], "rejected": [], "duplicates": [], "error": str(e)}
        if not resp.ok:
            return {"accepted": [], "rejected": [], "duplicates": [], "error": _error_detail(resp)}
        result = _safe_json(resp, {"accepted": [], "rejected": []})
        result.setdefault("duplicates", [])
        return result

    def get_job_status(self, job_id: str) -> dict:
        try:
            resp = requests.get(f"{self.base_url}/jobs/{job_id}", timeout=10)
        except requests.RequestException:
            # transient network problem — keep polling instead of crashing
            return {"status": "processing", "progress": 0, "stage": "reconnecting"}
        if not resp.ok:
            return {"status": "processing", "progress": 0, "stage": "reconnecting"}
        return _safe_json(resp, {"status": "processing", "progress": 0})

    # ── Documents ───────────────────────────────────────────────────────

    def get_documents(self, project_id: str) -> list:
        try:
            resp = requests.get(
                f"{self.base_url}/documents",
                params={"project_id": project_id},
                timeout=30,
            )
        except requests.RequestException:
            return []
        return _safe_json(resp, []) if resp.ok else []

    def delete_document(self, doc_id: str) -> dict:
        try:
            resp = requests.delete(f"{self.base_url}/documents/{doc_id}", timeout=300)
        except requests.RequestException as e:
            return {"status": "error", "error": str(e)}
        if not resp.ok:
            return {"status": "error", "error": _error_detail(resp)}
        return _safe_json(resp, {"status": "deleted"})

    def get_source_guide(self, doc_id: str) -> dict:
        try:
            resp = requests.get(
                f"{self.base_url}/documents/guide",
                params={"doc_id": doc_id},
                timeout=15,
            )
        except requests.RequestException:
            return {}
        return _safe_json(resp, {}) if resp.ok else {}

    def generate_brief(self, project_id: str, doc_ids=None) -> dict:
        try:
            resp = requests.post(
                f"{self.base_url}/brief",
                params=_with_docs({"project_id": project_id}, doc_ids),
                timeout=60,
            )
        except requests.RequestException:
            return {"brief": "Could not reach the backend."}
        return _safe_json(resp, {"brief": ""}) if resp.ok else {"brief": ""}

    # ── Projects ────────────────────────────────────────────────────────

    def list_projects(self) -> list:
        try:
            resp = requests.get(f"{self.base_url}/projects", timeout=10)
        except requests.RequestException:
            return []
        return _safe_json(resp, []) if resp.ok else []

    # ── Chat history ────────────────────────────────────────────────────

    def list_chats(self, project_id: str) -> list:
        try:
            resp = requests.get(f"{self.base_url}/chats", params={"project_id": project_id}, timeout=10)
        except requests.RequestException:
            return []
        return _safe_json(resp, []) if resp.ok else []

    def get_chat(self, session_id: str) -> dict:
        """The saved chat, or {} if it does not exist (or the backend is unreachable)."""
        try:
            resp = requests.get(f"{self.base_url}/chats/{session_id}", timeout=15)
        except requests.RequestException:
            return {}
        return _safe_json(resp, {}) if resp.ok else {}

    def delete_chat(self, session_id: str) -> bool:
        try:
            resp = requests.delete(f"{self.base_url}/chats/{session_id}", timeout=15)
        except requests.RequestException:
            return False
        return resp.ok

    # ── Query ───────────────────────────────────────────────────────────

    def query_stream(self, question: str, project_id: str, session_id: str, doc_ids=None):
        """Returns a streaming response object. `doc_ids` limits the search to those documents."""
        body = {
            "question":   question,
            "project_id": project_id,
            "session_id": session_id,
            "stream":     True,
        }
        if doc_ids:
            body["doc_ids"] = list(doc_ids)
        return requests.post(
            f"{self.base_url}/query",
            json=body,
            stream=True,
            timeout=120,
        )

    @staticmethod
    def _error_events(response):
        """Events for a non-200 reply (the stream never started)."""
        status = response.status_code
        try:
            body = response.text or ""
        except Exception:
            body = ""
        low = body.lower()
        if status == 429 or "rate_limit" in low or "ratelimit" in low or (status == 500 and ("rate" in low or "429" in body)):
            text = ("⚠️ **Rate limit reached.** The AI model has hit its daily token limit. "
                    "Please wait a few minutes and try again.")
        else:
            text = (f"⚠️ **Server error ({status}).** Something went wrong on the backend. "
                    "Please try again shortly.")
        yield {"type": "token", "content": text, "replace": True}

    def iter_stream(self, response):
        """
        Yields the server's events as they arrive:
          {"type": "status",   "stage": "searching" | "reasoning" | "sources"}
          {"type": "token",    "content": "...", "replace": bool?}
          {"type": "metadata", "citations": [...], "confidence": 0.87, ...}
        """
        if not response.ok:
            yield from self._error_events(response)
            return

        for line in response.iter_lines():
            if not line:
                continue
            line = line.decode("utf-8") if isinstance(line, bytes) else line
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                return
            try:
                yield json.loads(payload)
            except json.JSONDecodeError:
                pass

    def parse_stream(self, response) -> tuple[str, dict]:
        """
        Reads a whole streaming response and returns:
          (full_answer_text, metadata_dict)
        metadata contains: citations, confidence, follow_up_questions
        """
        full_answer = ""
        metadata    = {}
        for event in self.iter_stream(response):
            kind = event.get("type")
            if kind == "token":
                if event.get("replace"):
                    full_answer = ""
                full_answer += event.get("content", "")
            elif kind == "metadata":
                metadata = event
        return full_answer, metadata

    # ── Unique Features ─────────────────────────────────────────────────

    def run_contradictions(self, project_id: str) -> list:
        """Runs pipeline synchronously — returns results directly when done."""
        try:
            resp = requests.post(
                f"{self.base_url}/contradictions/run",
                params={"project_id": project_id},
                timeout=300,
            )
        except requests.RequestException:
            return []        # the tab then shows the stored results and the scan status
        return _safe_json(resp, []) if resp.ok else []

    def get_contradictions(self, project_id: str, doc_ids=None) -> list:
        try:
            resp = requests.get(
                f"{self.base_url}/contradictions",
                params=_with_docs({"project_id": project_id}, doc_ids),
                timeout=20,
            )
        except requests.RequestException:
            return []
        return _safe_json(resp, []) if resp.ok else []

    def get_contradiction_status(self, project_id: str) -> dict:
        """What the last scan managed to do (see scan_notice in formatting.py)."""
        quiet = {"scanned": False, "complete": True, "checks_total": 0, "checks_failed": 0,
                 "reason": "", "found": 0, "scanned_at": None}
        try:
            resp = requests.get(
                f"{self.base_url}/contradictions/status",
                params={"project_id": project_id},
                timeout=20,
            )
        except requests.RequestException:
            return quiet
        return _safe_json(resp, quiet) if resp.ok else quiet

    def run_gaps(self, project_id: str, doc_ids=None) -> list:
        """Runs pipeline synchronously — returns results directly when done."""
        resp = requests.post(
            f"{self.base_url}/gaps/run",
            params=_with_docs({"project_id": project_id}, doc_ids),
            timeout=300,
        )
        return _safe_json(resp, []) if resp.ok else []

    def get_gaps(self, project_id: str) -> list:
        resp = requests.get(
            f"{self.base_url}/gaps",
            params={"project_id": project_id},
        )
        return _safe_json(resp, []) if resp.ok else []

    def run_questions(self, project_id: str, topic: str = "", doc_ids=None) -> list:
        """Runs pipeline synchronously — returns results directly when done."""
        resp = requests.post(
            f"{self.base_url}/questions/run",
            params=_with_docs({"project_id": project_id, "topic": topic}, doc_ids),
            timeout=300,
        )
        return _safe_json(resp, []) if resp.ok else []

    def get_questions(self, project_id: str) -> list:
        resp = requests.get(
            f"{self.base_url}/questions",
            params={"project_id": project_id},
        )
        return _safe_json(resp, []) if resp.ok else []

    def run_insights(self, project_id: str, topic: str = "", doc_ids=None) -> list:
        """Runs pipeline synchronously — returns results directly when done."""
        resp = requests.post(
            f"{self.base_url}/insights/run",
            params=_with_docs({"project_id": project_id, "topic": topic}, doc_ids),
            timeout=300,
        )
        return _safe_json(resp, []) if resp.ok else []

    def get_insights(self, project_id: str) -> list:
        resp = requests.get(
            f"{self.base_url}/insights",
            params={"project_id": project_id},
        )
        return _safe_json(resp, []) if resp.ok else []

    def get_timeline(self, project_id: str, doc_ids=None) -> list:
        resp = requests.post(
            f"{self.base_url}/timeline",
            params=_with_docs({"project_id": project_id}, doc_ids),
            timeout=120,
        )
        if not resp.ok:
            return []
        body = _safe_json(resp, {})
        self.last_timeline_error = body.get("error", "")
        return body.get("timeline", [])

    # ── Health ──────────────────────────────────────────────────────────

    def is_online(self) -> bool:
        """Try up to 3 times (6s total) — backend may still be loading models."""
        import time
        for attempt in range(3):
            try:
                resp = requests.get(f"{self.base_url}/health", timeout=3)
                if resp.status_code == 200:
                    return True
            except Exception:
                pass
            if attempt < 2:
                time.sleep(2)
        return False


api = APIClient()
