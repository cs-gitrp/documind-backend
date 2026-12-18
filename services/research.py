"""
Deep research: one question becomes a plan, the plan is researched across the library, the web and the person's
connected apps, and the findings are written up as a sectioned report in which every sentence cites its source.

1. Plan: 3-6 sub-questions (the "plan" role), shown at once.
2. Gather, per sub-question: the library (pooled search across the chosen documents); the web when the library is
   weak on it (saves the monthly search quota); the connected apps when the apps switch is on. Each source is
   numbered once for the whole report.
3. Findings, per sub-question: short statements through the structured contract (cited, checked against their
   sources; unsupported ones dropped), like every other generated item.
4. Summary and cross-check: the key conclusions, and where sources disagree, both checked the same way.
The report streams as snapshots (kind "research"): the web app shows the plan filling in, then the report.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator

from pydantic import BaseModel, Field

from services import features, structured
from services.structured import Cited

logger = logging.getLogger(__name__)
features.register("research", default=True)

MAX_QUESTIONS = 5
PER_QUESTION = 4               # library passages per sub-question
WEB_WHEN_BELOW = 0.35          # library best rerank under this: also ask the web
APP_PASSAGES = 3

_ASK = re.compile(
    r"\b(deep[- ]?(research|dive)|research(\s+(this|it|on|about|into))?|investigate|thorough(ly)?\s+(look|analysis|review)|"
    r"comprehensive\s+(analysis|review|overview|report)|everything\s+(there is\s+)?(to know\s+)?about|full\s+analysis|"
    r"in[- ]depth\s+(look|analysis|report|review))\b",
    re.I,
)


def wants_research(question: str) -> bool:
    return bool(_ASK.search(question))


class Plan(BaseModel):
    title: str = Field(description="a short title for the report, at most 8 words")
    questions: list[str] = Field(description="3-5 focused sub-questions that together answer the request")


class Finding(Cited):
    text: str = Field(description="one or two sentences stating what the sources say, specific (names, numbers, dates)")


class Section(BaseModel):
    findings: list[Finding] = Field(description="2-5 findings that answer the sub-question")


class Summary(BaseModel):
    points: list[Finding] = Field(description="3-5 key conclusions across the whole report")
    conflicts: list[Finding] = Field(default_factory=list, description="places where sources disagree or contradict "
                                                                       "each other, citing both sides; empty if none")


def plan(question: str, doc_names: list[str]) -> Plan:
    from services.claim_check import parse_json_object
    from services.llm_router import AllProvidersFailed, complete

    prompt = (f"Plan research for this request: {question}\nThe person's documents: {', '.join(doc_names[:12]) or 'none'}.\n"
              f"Split it into 3-{MAX_QUESTIONS} focused sub-questions that together answer it, in a sensible order, "
              'each answerable on its own. Return ONLY JSON: {"title": "...", "questions": ["...", "..."]}')
    try:
        raw, _ = complete("plan", [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=600)
        got = parse_json_object(raw) or {}
        qs = [str(q).strip() for q in got.get("questions") or [] if str(q).strip()][:MAX_QUESTIONS]
        if qs:
            return Plan(title=str(got.get("title") or question)[:80], questions=qs)
    except AllProvidersFailed:
        pass
    return Plan(title=question[:80], questions=[question])


def _doc_passages(docs: list, q: str) -> list[dict]:
    from services import library_search

    if not docs:
        return []
    return [{**c, "origin": "doc"} for c in library_search.search(docs, q, top_k=PER_QUESTION)]


def _web_passages(q: str) -> list[dict]:
    from services import web_lookup

    if not web_lookup.enabled():
        return []
    try:
        pages, _ = web_lookup.search(q)
    except Exception as e:  # noqa: BLE001 — the web is optional: research goes on without it
        logger.warning("research web search failed: %s", e)
        return []
    return [{**p, "origin": "web"} for p in web_lookup.passages(q, pages, k=3)] if pages else []


def _app_passages(owner: str, q: str) -> list[dict]:
    from services import web_lookup
    from services.connectors import apps_search

    apps = apps_search.ready_apps(owner)
    if not apps:
        return []
    words = apps_search.keywords(q) or q
    pages = []
    for app, fn in (("notion", lambda: apps_search._notion(owner, q, 1)), ("linear", lambda: apps_search._linear(owner, words)),
                    ("atlassian", lambda: apps_search._atlassian(owner, words)), ("calendar", lambda: apps_search._calendar(owner, words)),
                    ("github", lambda: apps_search._github(owner, words))):
        if app in apps:
            try:
                pages += fn()
            except Exception as e:  # noqa: BLE001 — one app failing mustn't stop the research
                logger.info("research: %s search failed: %s", app, e)
    return [{**p, "origin": "app"} for p in web_lookup.passages(q, pages, k=APP_PASSAGES)] if pages else []


def _source(n: int, p: dict) -> dict:
    if p["origin"] == "doc":
        return {"n": n, "origin": "doc", "title": p.get("doc_name") or "document", "page": p.get("page"),
                "doc_id": p.get("doc_id"), "chunk_id": p.get("chunk_id"), "text": p["chunk"][:300]}
    return {"n": n, "origin": p["origin"], "title": p.get("title") or p.get("site") or "", "url": p.get("url"),
            "site": p.get("site"), "provider": p.get("provider"), "text": p["chunk"][:300]}


def run(question: str, docs: list, owner: str | None, *, web: bool = True, apps: bool = True) -> Iterator[dict]:
    """Yields report snapshots; the last has status "done" (or "failed" with a reason)."""
    from services.followups import MIN_RERANK

    names = [d.filename for d in docs]
    state: dict = {"kind": "research", "question": question, "status": "planning", "title": question[:80],
                   "steps": [], "summary": [], "sections": [], "conflicts": [], "sources": [], "verified": True, "dropped": 0}
    yield state
    p = plan(question, names)
    state.update(title=p.title, status="researching",
                 steps=[{"q": q, "status": "waiting", "docs": 0, "web": 0, "apps": 0} for q in p.questions])
    yield state

    pool: list[dict] = []                      # every source once, numbered for the whole report
    key = lambda x: (x.get("doc_id"), x.get("chunk_id")) if x["origin"] == "doc" else (x.get("url"), x["chunk"][:80])  # noqa: E731
    numbered: dict = {}
    gathered: list[list[int]] = []
    for i, q in enumerate(p.questions):
        state["steps"][i]["status"] = "searching"
        yield state
        found = _doc_passages(docs, q)
        best = max((float(c.get("rerank_score", 0)) for c in found), default=0.0)
        found = [c for c in found if float(c.get("rerank_score", 0)) >= MIN_RERANK / 2]
        if web and best < WEB_WHEN_BELOW:
            found += _web_passages(q)
        if apps and owner:
            found += _app_passages(owner, q)
        ids = []
        for c in found:
            k = key(c)
            if k not in numbered:
                pool.append(c)
                numbered[k] = len(pool)
            ids.append(numbered[k])
        gathered.append(ids)
        st = state["steps"][i]
        st.update(status="found", docs=sum(c["origin"] == "doc" for c in found), web=sum(c["origin"] == "web" for c in found),
                  apps=sum(c["origin"] == "app" for c in found))
        yield state

    if not pool:
        state.update(status="failed", reason="Nothing in your documents, the web or your apps covers this yet.")
        yield state
        return
    state["sources"] = [_source(n + 1, c) for n, c in enumerate(pool)]
    state["status"] = "writing"
    yield state

    used: set[int] = set()
    for i, q in enumerate(p.questions):
        local = [pool[n - 1] for n in gathered[i]]
        section = {"heading": q, "findings": []}
        if local:
            task = (f"Answer this part of a research report: {q}\n(The whole request: {question})\n"
                    "Write 2-5 findings, each one or two specific sentences, citing the passages they come from. "
                    "Use only what the passages state; where they disagree, say so.")
            try:
                r = structured.generate(Section, task, local, role="answer", max_tokens=1500)
                state["dropped"] += r.dropped_uncited + r.dropped_unsupported
                state["verified"] = state["verified"] and r.verified
                for f in r.data.findings:
                    cites = sorted({gathered[i][c - 1] for c in f.cites if 1 <= c <= len(gathered[i])})
                    if f.text.strip() and cites:
                        section["findings"].append({"text": f.text.strip(), "cites": cites, "support": f.support})
                        used.update(cites)
            except structured.StructuredError as e:
                logger.warning("research section failed: %s", e)
        state["sections"].append(section)
        state["steps"][i]["status"] = "done"
        yield state

    cited = sorted(used)
    if cited:
        local = [pool[n - 1] for n in cited]
        task = (f"Summarise a research report on: {question}\nGive the 3-5 key conclusions across all the passages, and "
                "list any places where the passages disagree or contradict each other (cite both sides). Use only what "
                "the passages state.")
        try:
            r = structured.generate(Summary, task, local, role="answer", max_tokens=1500)
            to_global = lambda cs: sorted({cited[c - 1] for c in cs if 1 <= c <= len(cited)})  # noqa: E731
            state["summary"] = [{"text": f.text.strip(), "cites": to_global(f.cites), "support": f.support}
                                for f in r.data.points if f.text.strip() and f.cites]
            state["conflicts"] = [{"text": f.text.strip(), "cites": to_global(f.cites), "support": f.support}
                                  for f in r.data.conflicts if f.text.strip() and f.cites]
            state["dropped"] += r.dropped_uncited + r.dropped_unsupported
        except structured.StructuredError as e:
            logger.warning("research summary failed: %s", e)
    state["status"] = "done" if any(s["findings"] for s in state["sections"]) else "failed"
    if state["status"] == "failed":
        state["reason"] = "The sources found didn't support a report: try a narrower question."
    yield state


def markdown(r: dict) -> str:
    """The report as text (history, share, export), with [n] citations and the sources listed."""
    marks = lambda cs: "".join(f"[{c}]" for c in cs)  # noqa: E731
    lines = [f"# {r['title']}", ""]
    if r.get("summary"):
        lines += ["**Key findings**", "", *[f"- {p['text']} {marks(p['cites'])}" for p in r["summary"]], ""]
    for s in r["sections"]:
        if s["findings"]:
            lines += [f"## {s['heading']}", "", *[f"{f['text']} {marks(f['cites'])}" for f in s["findings"]], ""]
    if r.get("conflicts"):
        lines += ["## Where sources disagree", "", *[f"- {c['text']} {marks(c['cites'])}" for c in r["conflicts"]], ""]
    lines += ["## Sources", ""]
    for s in r["sources"]:
        where = f"{s['title']}, page {s['page']}" if s["origin"] == "doc" else f"{s['title']} ({s.get('url') or s['origin']})"
        lines.append(f"{s['n']}. {where}")
    return "\n".join(lines)
