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
        self.last_error = ""     # why the last AI feature call (gaps, questions, ...) failed; "" = it worked

    def _run_ai(self, method: str, path: str, params: dict, timeout: int, default):
        """
        Call an AI feature endpoint. On failure return `default` and keep the reason in
        self.last_error (e.g. "The AI service's daily request limit is used up ...").
        """
        self.last_error = ""
        try:
            resp = requests.request(method, f"{self.base_url}{path}", params=params, timeout=timeout)
        except requests.Timeout:
            self.last_error = "This took too long and was stopped. Please try again."
            return default
        except requests.RequestException:
            self.last_error = "Could not reach the backend. Is it running?"
            return default
        if not resp.ok:
            detail = _error_detail(resp)
            self.last_error = detail if not detail.startswith("HTTP ") else (
                f"Something went wrong on the backend ({detail}). Please try again.")
            return default
        return _safe_json(resp, default)

    # ── Upload ──────────────────────────────────────────────────────────

    def upload_pdfs(self, files: list, project_id: str) -> dict:
        import mimetypes
        file_tuples = [
            ("files", (f.name, f.getvalue(), mimetypes.guess_type(f.name)[0] or "application/octet-stream"))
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

    # ── Page view (cited sentence highlighted in the PDF) ───────────────

    def get_page_image(self, chunk_id: str = "", quote: str = "", doc_id: str = "",
                       page: int = 0, zoom: float = 1.5) -> dict:
        """
        The PDF page behind a citation (chunk_id) or any page of a document (doc_id + page),
        as PNG bytes with the quote highlighted. Returns {"png", "page", "mode", "coverage",
        "note"} or {"error"}.
        """
        params = {"quote": (quote or "")[:2000], "zoom": zoom}
        if chunk_id:
            url = f"{self.base_url}/chunks/{chunk_id}/page-image"
        else:
            url = f"{self.base_url}/documents/{doc_id}/page-image"
            params["page"] = page
        try:
            resp = requests.get(url, params=params, timeout=30)
        except requests.RequestException as e:
            return {"error": str(e)}
        if not resp.ok:
            return {"error": _error_detail(resp)}
        h = resp.headers
        try:
            coverage = float(h.get("X-Coverage", "0"))
        except ValueError:
            coverage = 0.0
        return {"png": resp.content, "page": int(h.get("X-Page", page or 0) or 0),
                "mode": h.get("X-Highlight", "none"), "coverage": coverage,
                "note": h.get("X-Note", "")}

    def read_visuals(self, doc_id: str, redo: bool = False) -> dict:
        """Start reading the tables & figures of an older upload (redo: read them again).
        Returns {"job_id"} or {"error"}."""
        try:
            resp = requests.post(f"{self.base_url}/documents/{doc_id}/visuals",
                                 params={"redo": "true"} if redo else None, timeout=60)
        except requests.RequestException as e:
            return {"error": str(e)}
        if not resp.ok:
            return {"error": _error_detail(resp)}
        return _safe_json(resp, {})

    # ── Quality check ───────────────────────────────────────────────────

    def get_eval_report(self, project_id: str) -> dict:
        try:
            resp = requests.get(f"{self.base_url}/eval/report", params={"project_id": project_id}, timeout=15)
        except requests.RequestException:
            return {"latest": None}
        return _safe_json(resp, {"latest": None}) if resp.ok else {"latest": None}

    def get_eval_questions(self, project_id: str) -> dict:
        try:
            resp = requests.get(f"{self.base_url}/eval/questions", params={"project_id": project_id}, timeout=15)
        except requests.RequestException:
            return {"questions": []}
        return _safe_json(resp, {"questions": []}) if resp.ok else {"questions": []}

    def create_eval_questions(self, project_id: str, per_doc: int = 4) -> dict:
        try:
            resp = requests.post(f"{self.base_url}/eval/questions",
                                 params={"project_id": project_id, "per_doc": per_doc}, timeout=15)
        except requests.RequestException as e:
            return {"error": str(e)}
        return _safe_json(resp, {}) if resp.ok else {"error": _error_detail(resp)}

    def run_eval(self, project_id: str, answers: bool = False) -> dict:
        try:
            resp = requests.post(f"{self.base_url}/eval/run",
                                 params={"project_id": project_id, "answers": str(bool(answers)).lower()},
                                 timeout=15)
        except requests.RequestException as e:
            return {"error": str(e)}
        return _safe_json(resp, {}) if resp.ok else {"error": _error_detail(resp)}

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
        """{"brief": text}; on failure {"brief": "", "error": reason}."""
        body = self._run_ai("POST", "/brief", _with_docs({"project_id": project_id}, doc_ids), 60, None)
        if body is None:
            return {"brief": "", "error": self.last_error}
        return body

    # ── Projects ────────────────────────────────────────────────────────

    def list_projects(self) -> list:
        try:
            resp = requests.get(f"{self.base_url}/projects", timeout=10)
        except requests.RequestException:
            return []
        return _safe_json(resp, []) if resp.ok else []

    # ── Chat history ────────────────────────────────────────────────────

    def list_chats(self, project_id: str, query: str = "") -> list:
        """The project's saved chats; with `query`, only those containing all its words."""
        params = {"project_id": project_id}
        if (query or "").strip():
            params["q"] = query.strip()
        try:
            resp = requests.get(f"{self.base_url}/chats", params=params, timeout=10)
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

    def query_stream(self, question: str, project_id: str, session_id: str, doc_ids=None, fresh=False):
        """Returns a streaming response object. `doc_ids` limits the search to those documents;
        `fresh` answers anew even if the same question was answered before."""
        body = {
            "question":   question,
            "project_id": project_id,
            "session_id": session_id,
            "stream":     True,
        }
        if fresh:
            body["fresh"] = True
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
        # On failure: [] and the reason in self.last_error
        return self._run_ai("POST", "/gaps/run", _with_docs({"project_id": project_id}, doc_ids), 300, [])

    def get_gaps(self, project_id: str) -> list:
        resp = requests.get(
            f"{self.base_url}/gaps",
            params={"project_id": project_id},
        )
        return _safe_json(resp, []) if resp.ok else []

    def run_questions(self, project_id: str, topic: str = "", doc_ids=None) -> list:
        """Runs pipeline synchronously — returns results directly when done."""
        # On failure: [] and the reason in self.last_error
        return self._run_ai("POST", "/questions/run", _with_docs({"project_id": project_id, "topic": topic}, doc_ids), 300, [])

    def get_questions(self, project_id: str) -> list:
        resp = requests.get(
            f"{self.base_url}/questions",
            params={"project_id": project_id},
        )
        return _safe_json(resp, []) if resp.ok else []

    def run_insights(self, project_id: str, topic: str = "", doc_ids=None) -> list:
        """Runs pipeline synchronously — returns results directly when done."""
        # On failure: [] and the reason in self.last_error
        return self._run_ai("POST", "/insights/run", _with_docs({"project_id": project_id, "topic": topic}, doc_ids), 300, [])

    def get_insights(self, project_id: str) -> list:
        resp = requests.get(
            f"{self.base_url}/insights",
            params={"project_id": project_id},
        )
        return _safe_json(resp, []) if resp.ok else []

    def get_timeline(self, project_id: str, doc_ids=None) -> list:
        body = self._run_ai("POST", "/timeline", _with_docs({"project_id": project_id}, doc_ids), 180, {})
        self.last_timeline_error = self.last_error or (body or {}).get("error", "")
        return (body or {}).get("timeline", [])

    # ── Health ──────────────────────────────────────────────────────────

    def get_ai_status(self) -> dict:
        """{"backup_active": bool, "reason": ..., "main_model": ..., "backup_model": ...}; {} if unknown."""
        try:
            resp = requests.get(f"{self.base_url}/ai/status", timeout=3)
        except requests.RequestException:
            return {}
        return _safe_json(resp, {}) if resp.ok else {}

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
