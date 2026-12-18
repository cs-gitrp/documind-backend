"""
DocuMind for Python: ask your documents from code, with the same citations and checks as the web app.

    from documind_sdk import DocuMind

    dm = DocuMind(api_key="dvl_...")                    # Settings → Connect an AI assistant → "Or with a key"
    doc = dm.upload("contract.pdf")                     # waits until it's indexed
    a = dm.ask("When can the tenant end the lease?", document_id=doc["id"])
    print(a.text)                                       # the answer, with [n] citations
    for s in a.sources: print(s["page"], s["text"][:80])

    table = dm.extract_table("extract the vendor, amount and due date from these invoices")
    open("invoices.csv", "w").write(table.csv)

    report = dm.research("how do these policies treat remote work?")
    print(report.markdown)

The key is a device key from your library (it acts as your library, revocable in Settings). Every call goes to
the DocuMind API; nothing else is contacted.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

__version__ = "0.1.0"
DEFAULT_URL = "https://cs-hug-documind.hf.space"

_MARKER = re.compile(r"\n?⟦(\w[\w-]*) (\{.*?\}|\[.*?\])⟧\n?", re.S)
_TAIL = re.compile(r"\n?__SESSION_ID__(.*?)__SOURCES__(.*)$", re.S)


class DocuMindError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"{status}: {message}")
        self.status = status


@dataclass
class Answer:
    text: str
    sources: list[dict]
    session_id: str | None
    route: dict | None = None
    visual: dict | None = None
    claims: list[dict] | None = None
    web: dict | None = None
    raw_markers: dict[str, Any] = field(default_factory=dict)


@dataclass
class Table:
    fields: list[str]
    rows: list[dict]

    @property
    def csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["Document", *self.fields])
        for r in self.rows:
            w.writerow([r["filename"], *[(r["cells"].get(f) or {}).get("value", "") for f in self.fields]])
        return buf.getvalue()


@dataclass
class Report:
    title: str
    markdown: str
    key_findings: list[str]
    sources: list[dict]
    raw: dict


def parse_stream(body: str) -> Answer:
    """The chat stream's text, markers (route, visual, claims, web …) and the trailing session id and sources."""
    markers: dict[str, Any] = {}

    def take(m: re.Match) -> str:
        try:
            markers[m.group(1)] = json.loads(m.group(2))     # the last of a kind wins (live tables send snapshots)
        except ValueError:
            pass
        return "\n"

    tail = _TAIL.search(body)
    session_id, sources = (tail.group(1), json.loads(tail.group(2) or "[]")) if tail else (None, [])
    text = _MARKER.sub(take, body[: tail.start()] if tail else body).strip()
    return Answer(text=text, sources=sources, session_id=session_id, route=markers.get("route"), visual=markers.get("visual"),
                  claims=markers.get("claims"), web=markers.get("web"), raw_markers=markers)


class DocuMind:
    def __init__(self, api_key: str, base_url: str = DEFAULT_URL, *, timeout: float = 180.0, http: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self._http = http or httpx.Client(base_url=self.base_url, timeout=timeout)
        self._headers = {"X-Client-Id": api_key}

    # ── plumbing ──
    def _req(self, method: str, path: str, **kw) -> httpx.Response:
        r = self._http.request(method, path, headers={**self._headers, **kw.pop("headers", {})}, **kw)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text[:300]
            raise DocuMindError(r.status_code, str(detail))
        return r

    # ── library ──
    def documents(self) -> list[dict]:
        return self._req("GET", "/api/documents/").json()

    def upload(self, path: str | Path, *, wait: bool = True, poll_s: float = 2.0, timeout_s: float = 600) -> dict:
        p = Path(path)
        with p.open("rb") as f:
            doc = self._req("POST", "/api/documents/upload", files={"file": (p.name, f)}).json()
        if not wait:
            return doc
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            d = next((x for x in self.documents() if x["id"] == doc["id"]), None)
            if d and d["status"] in ("indexed", "failed"):
                if d["status"] == "failed":
                    raise DocuMindError(422, d.get("error") or "the document couldn't be read")
                return d
            time.sleep(poll_s)
        raise DocuMindError(408, "still indexing; call documents() later")

    def redacted(self, document_id: str, out: str | Path, kinds: list[str] | None = None) -> Path:
        """Save a copy with personal data removed (all kinds the scan found, or just `kinds`)."""
        r = self._req("GET", f"/api/documents/{document_id}/redacted", params={"kinds": ",".join(kinds or [])})
        Path(out).write_bytes(r.content)
        return Path(out)

    # ── asking ──
    def ask(self, question: str, *, document_id: str | None = None, document_ids: list[str] | None = None,
            mode: str = "auto", session_id: str | None = None, web: bool = True) -> Answer:
        """One answer, from one document (document_id) or across several (document_ids) or the whole library."""
        body: dict[str, Any] = {"query": question, "mode": mode, "session_id": session_id, "web": web}
        if document_id:
            body["document_id"] = document_id
        elif document_ids:
            body["document_ids"] = document_ids
        return parse_stream(self._req("POST", "/api/chat/", json=body).text)

    def extract_table(self, request: str, *, document_ids: list[str] | None = None) -> Table:
        """One row per document, one column per field; empty where a document doesn't state it."""
        a = self.ask(request, document_ids=document_ids)
        v = a.visual or {}
        if v.get("kind") != "extraction":
            raise DocuMindError(422, a.text or "that request wasn't read as a table: name the fields to extract")
        return Table(fields=v["fields"], rows=v["rows"])

    def research(self, question: str, *, document_ids: list[str] | None = None, web: bool = True) -> Report:
        """A plan researched across the documents (and the web where they're weak), written up with citations."""
        q = question if re.search(r"\b(research|investigate|deep dive)\b", question, re.I) else f"Do a deep research on {question}"
        a = self.ask(q, document_ids=document_ids, web=web)
        v = a.visual or {}
        if v.get("kind") != "research":
            raise DocuMindError(422, a.text or "research didn't run")
        return Report(title=v["title"], markdown=a.text, key_findings=[p["text"] for p in v.get("summary", [])],
                      sources=v.get("sources", []), raw=v)
