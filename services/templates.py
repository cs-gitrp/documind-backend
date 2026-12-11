"""
D2 Templates (PRD D2, TRD §6 D2): one-click structured jobs (contract review, paper digest, meeting notes to
actions, policy summary).

A template is a YAML file in services/data/templates/ with a fixed plan of sections. Each section has its own
search question and instructions:
  1. hybrid retrieval (dense + BM25 + rerank) for the section's question, top 6 passages. No reranker score
     bar: section questions are compound ("start, length and renewal") and the cross-encoder scores them near
     zero even on the passage that answers them (0.03 for "who are the parties" on a lease that names them),
     so a bar would mark real sections not found. Emptiness is decided by the model and the verifier instead,
     and the eval's wrong-template pairs check that it doesn't fill sections a document lacks;
  2. cited, verified items through services/structured.py (the same pipeline as the brief);
  3. a section the document doesn't cover is marked "not_found", never filled in. A section whose items
     couldn't be checked right now is marked "unavailable" (a template promises its items are in the document).
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from services import artifacts, features, jobs, structured
from services.structured import Cited

logger = logging.getLogger(__name__)
features.register("templates", default=True)

VERSION = "1"
DIR = Path(__file__).resolve().parent / "data" / "templates"
TOP_K = 6                 # passages read per section
MAX_ITEMS = 8             # items kept per section


class TemplateError(ValueError):
    pass


@lru_cache(maxsize=1)
def templates() -> dict[str, dict]:
    """All templates by id, validated (a broken file fails loudly at startup, not on a user's click)."""
    out: dict[str, dict] = {}
    for path in sorted(DIR.glob("*.yaml")):
        t = yaml.safe_load(path.read_text(encoding="utf-8"))
        for key in ("id", "title", "description", "sections"):
            if not t.get(key):
                raise TemplateError(f"{path.name}: missing {key}")
        if t["id"] != path.stem:
            raise TemplateError(f"{path.name}: id {t['id']!r} must match the file name")
        ids = [s.get("id") for s in t["sections"]]
        if len(set(ids)) != len(ids):
            raise TemplateError(f"{path.name}: duplicate section ids")
        for s in t["sections"]:
            for key in ("id", "title", "question", "instructions"):
                if not str(s.get(key) or "").strip():
                    raise TemplateError(f"{path.name}: section {s.get('id')!r} missing {key}")
        out[t["id"]] = t
    return out


def catalogue() -> list[dict]:
    """What the web app lists: id, title, description, what it's for, and section titles."""
    return [{"id": t["id"], "title": t["title"], "description": t["description"], "for": t.get("for", ""),
             "sections": [s["title"] for s in t["sections"]]} for t in templates().values()]


class Point(Cited):
    text: str = Field(description="one point, close to the passage's wording, with names, numbers and dates exactly as written")


class SectionItems(BaseModel):
    items: list[Point] = Field(description=f"at most {MAX_ITEMS} points; an empty list if the passages don't cover this")


TASK = """You are filling one section of a "{template}" for the document "{filename}".
Section: {title}
Question: {question}
What to include: {instructions}

List the points these passages state that answer the question. If the passages don't answer it, return an
empty list: never fill a section with background, guesses or things the passages only hint at."""


def _section(doc_id: str, filename: str, template: dict, section: dict) -> tuple[dict, list[str]]:
    from services.retrieval import retrieve_hybrid

    base = {"id": section["id"], "title": section["title"], "question": section["question"], "items": []}
    passages = list(retrieve_hybrid(doc_id, section["question"], top_k=TOP_K, rerank_query=section["question"]))
    if not passages:
        return {**base, "status": "not_found", "reason": "no passage matches this section"}, []
    passages.sort(key=lambda h: h["chunk_id"])            # document order reads better than score order
    task = TASK.format(template=template["title"], filename=filename, title=section["title"],
                       question=section["question"], instructions=section["instructions"])
    try:
        r = structured.generate(SectionItems, task, passages, role="rewrite", max_tokens=2000)
    except structured.StructuredError as e:
        logger.warning("template %s/%s failed: %s", template["id"], section["id"], e)
        return {**base, "status": "unavailable", "reason": str(e)}, []
    if not r.verified:
        return {**base, "status": "unavailable", "reason": "could not check the items against the document"}, r.models
    seen: set[str] = set()
    items = []
    for p in r.data.items:  # type: ignore[attr-defined]
        key = " ".join(p.text.lower().split())
        if not key or key in seen:
            continue
        seen.add(key)
        items.append({"text": p.text.strip(), "support": p.support,
                      "cites": [{"chunk_id": int(passages[c - 1]["chunk_id"]), "page": passages[c - 1].get("page")}
                                for c in p.cites]})
    status = "found" if items else "not_found"
    out = {**base, "status": status, "items": items[:MAX_ITEMS],
           "dropped_unsupported": r.dropped_unsupported, "dropped_uncited": r.dropped_uncited}
    if status == "not_found":
        out["reason"] = "the matching passages don't state this" if not (r.dropped_unsupported or r.dropped_uncited) \
            else "nothing found could be checked against the document"
    return out, r.models


def build(doc_id: str, filename: str, template_id: str, report: jobs.Report) -> jobs.BuildOutput:
    t = templates().get(template_id)
    if not t:
        raise jobs.UserFacingError(f"Unknown template {template_id!r}.")
    sections, models = [], []
    n = len(t["sections"])
    for i, s in enumerate(t["sections"]):
        report(f"{s['title']} ({i + 1} of {n})", 5 + 90 * i / n)
        try:
            sec, used = _section(doc_id, filename, t, s)
        except FileNotFoundError as e:
            raise jobs.UserFacingError("This document's index is missing. Re-upload it to use templates.") from e
        sections.append(sec)
        models += used
    if all(s["status"] == "unavailable" for s in sections):
        raise jobs.UserFacingError("Could not fill this template right now (the language model is busy). Try again later.")
    payload = {"template": {"id": t["id"], "title": t["title"]}, "sections": sections,
               "stats": {k: sum(x["status"] == k for x in sections) for k in ("found", "not_found", "unavailable")}}
    payload["markdown"] = markdown(payload, filename)
    return jobs.BuildOutput(payload=payload, models=sorted(set(models)))


def check_params(params: dict) -> str | None:
    if set(params) != {"template"} or params["template"] not in templates():
        return f"Choose one of the templates: {', '.join(templates())}."
    return None


@artifacts.register("template", version=VERSION, feature="templates", est_tokens=4000 * 6, check_params=check_params)
def build_template(doc, params, report):
    return build(doc.id, doc.filename, str((params or {}).get("template", "")), report)


def markdown(payload: dict, filename: str = "") -> str:
    """The filled template as Markdown (pages cited), for copy and export."""
    lines = [f"# {payload['template']['title']}" + (f": {filename}" if filename else ""), ""]
    for s in payload["sections"]:
        lines.append(f"## {s['title']}")
        if s["status"] == "found":
            for it in s["items"]:
                pages = sorted({c["page"] for c in it["cites"] if c.get("page")})
                lines.append(f"- {it['text']}" + (f" (p. {', '.join(map(str, pages))})" if pages else ""))
        elif s["status"] == "not_found":
            lines.append("_Not found in this document._")
        else:
            lines.append("_Could not be checked right now._")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
