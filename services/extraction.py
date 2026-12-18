"""
Extract a table across documents ("pull vendor, amount and due date from these invoices"): one row per document,
one column per field the person asked for. The table fills in live as each document is read.

1. Fields: the question names them ("extract X, Y and Z"); otherwise a short model call picks 2-8 columns.
2. Per document, in parallel (3 at a time): retrieve the passages that mention the fields, then one structured call
   fills the row. Every cell cites its passages and goes through the same claim check as answers. An unsupported or
   uncited cell becomes "not stated" (never a guess), so an empty cell means the document doesn't say.
3. The result travels as a visual (kind "extraction"): the web app draws the table, shows each cell's passage on
   hover, and exports CSV. The same table as Markdown is the message text (history, share, export).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed

from pydantic import BaseModel, Field

from services import features, structured
from services.structured import Cited

logger = logging.getLogger(__name__)
features.register("extraction", default=True)

MAX_DOCS = 20
MAX_FIELDS = 8
PASSAGES = 6
WORKERS = 3

_DOCS = (r"(documents?|docs?|files?|pdfs?|invoices?|contracts?|reports?|papers?|policies|policy|resumes?|cvs?|receipts?|"
         r"statements?|agreements?|leases?|proposals?|quotes?|bills?|articles?|studies)")
_ASK = re.compile(
    rf"\b(extract|pull(\s+out)?|collect|gather|tabulate|compile)\b.*\b(from|for|in|across|out of)\s+(each|every|all|these|the|my)\b"
    rf"|\bfor\s+(each|every)\s+{_DOCS}\b"
    rf"|\b(table|spreadsheet|grid|csv)\b.*\b(of|with|showing)\b.*\b(each|every|all|across)\s+(the\s+|my\s+|these\s+)?{_DOCS}\b"
    rf"|\bacross\s+(all\s+)?(my\s+|these\s+|the\s+)?{_DOCS}\b.*\b(table|columns?|fields?|spreadsheet)\b",
    re.I,
)


def wants_extraction(question: str) -> bool:
    return bool(_ASK.search(question))


# ── Fields ──

_LIST = re.compile(r"\b(?:extract|pull(?:\s+out)?|collect|gather|tabulate|compile|columns?|fields?)\b[:\s]+(.{3,200}?)"
                   r"(?:\s+\b(?:from|for|in|across|out of)\b|[.?!]|$)", re.I)


def fields_from_question(question: str) -> list[str]:
    """'extract the vendor, amount and due date from …' -> ['Vendor', 'Amount', 'Due date'] (no model call)."""
    m = _LIST.search(question)
    if not m:
        return []
    parts = re.split(r",|;|\band\b|&|/", m.group(1))
    out = []
    for p in parts:
        p = re.sub(r"^\s*(the|a|an|their|its|each|every)\s+", "", p.strip(" .:-"), flags=re.I).strip()
        if 1 <= len(p.split()) <= 5 and not re.fullmatch(r"(table|spreadsheet|columns?|fields?|details?|info(rmation)?)", p, re.I):
            out.append(p[:1].upper() + p[1:])
    return list(dict.fromkeys(out))[:MAX_FIELDS] if len(out) >= 1 else []


class _Fields(BaseModel):
    fields: list[str] = Field(description="2-8 short column names, in a useful order")


def plan_fields(question: str, sample: list[dict]) -> list[str]:
    """Columns for a question that doesn't list them ("make a table of these contracts"), from a sample of passages."""
    named = fields_from_question(question)
    if len(named) >= 1:
        return named
    from services.claim_check import parse_json_object
    from services.injection import REMINDER, Fence, fence_passages, system_message
    from services.llm_router import AllProvidersFailed, complete

    fence = Fence()
    user = (f"The user wants a table with one row per document. Their request: {question}\n\nPassages from some of the "
            f"documents:\n{fence_passages(sample, fence, limit=600)}\n\n{REMINDER}\n\nChoose 2-8 short column names that "
            'answer the request and that these documents state. Return ONLY JSON: {"fields": ["...", "..."]}')
    try:
        raw, _ = complete("plan", [system_message(fence, "You design tables of facts from documents."),
                                   {"role": "user", "content": user}], temperature=0.0, max_tokens=400)
    except AllProvidersFailed:
        return []
    got = (parse_json_object(raw) or {}).get("fields") or []
    return [str(f).strip()[:40] for f in got if str(f).strip()][:MAX_FIELDS]


# ── One document's row ──

class Cell(Cited):
    field: str = Field(description="the column name, exactly as given")
    value: str = Field(default="", description="the value as the passages state it, short; empty if they don't")

    def claim(self) -> str:
        return f"{self.field}: {self.value}" if self.value.strip() else ""


class Row(BaseModel):
    cells: list[Cell] = Field(description="one cell per column, in the order given")


TASK = """Fill one row of a table for this document. Columns: {fields}.
For each column, give the value the passages state for THIS document, short (a name, number, date or phrase), with the
passage numbers it comes from. If the passages don't state it, leave the value empty and cite nothing. Never guess,
compute or combine values from different things. The user asked: {question}"""


def extract_row(doc_id: str, filename: str, fields: list[str], question: str) -> dict:
    """{doc_id, filename, cells: {field: {value, cites: [{chunk_id, page, text}], support} | None}, error?}"""
    from services.retrieval import retrieve_hybrid

    row = {"doc_id": doc_id, "filename": filename, "cells": {f: None for f in fields}}
    # one search per field, merged: a single query for all the fields found passages for some and missed others
    # ("Key requirement" came back empty for a document that states it, 9 Dec)
    passages: list[dict] = []
    seen: set = set()
    try:
        for f in fields:
            for p in retrieve_hybrid(doc_id, f"{f} {question}"[:400], top_k=3):
                if p["chunk_id"] not in seen:
                    seen.add(p["chunk_id"])
                    passages.append(p)
    except FileNotFoundError:
        return {**row, "error": "not indexed"}
    passages = passages[:PASSAGES + 4]
    if not passages:
        return row
    try:
        r = structured.generate(Row, TASK.format(fields=", ".join(fields), question=question), passages,
                                role="answer", max_tokens=1500)
    except structured.StructuredError as e:
        logger.warning("extraction for %s failed: %s", filename, e)
        return {**row, "error": "couldn't read it right now"}
    wanted = {f.lower(): f for f in fields}
    for c in r.data.cells:
        f = wanted.get(c.field.strip().lower())
        if f and c.value.strip() and c.cites:
            row["cells"][f] = {
                "value": c.value.strip()[:200], "support": c.support,
                "cites": [{"chunk_id": passages[n - 1]["chunk_id"], "page": passages[n - 1]["page"],
                           "text": passages[n - 1]["chunk"][:240]} for n in c.cites if 1 <= n <= len(passages)],
            }
    return row


def run(docs: list, question: str) -> Iterator[dict]:
    """Yields snapshots {fields, rows, done, total} as rows arrive; the last has done == total."""
    docs = docs[:MAX_DOCS]
    sample = []
    if not fields_from_question(question):
        from services.brief import _spread, load_chunks

        for d in docs[:3]:
            try:
                sample += _spread(load_chunks(d.id), 2)
            except (FileNotFoundError, KeyError):
                continue
    fields = plan_fields(question, sample)
    if not fields:
        return
    rows: dict[str, dict] = {}
    snap = lambda: {"fields": fields, "rows": [rows[d.id] for d in docs if d.id in rows],  # noqa: E731
                    "pending": [{"doc_id": d.id, "filename": d.filename} for d in docs if d.id not in rows],
                    "done": len(rows), "total": len(docs)}
    yield snap()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(extract_row, d.id, d.filename, fields, question): d for d in docs}
        for fut in as_completed(futures):
            d = futures[fut]
            try:
                rows[d.id] = fut.result()
            except Exception as e:  # noqa: BLE001 — one document failing mustn't sink the table
                logger.warning("extraction row failed: %s", e)
                rows[d.id] = {"doc_id": d.id, "filename": d.filename, "cells": {f: None for f in fields}, "error": "failed"}
            yield snap()


def markdown(t: dict) -> str:
    """The table as text (history, share, export): "not stated" where a document doesn't say."""
    head = ["Document", *t["fields"]]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in t["rows"]:
        cells = [(r["cells"].get(f) or {}).get("value", "not stated").replace("|", "/") for f in t["fields"]]
        lines.append("| " + " | ".join([r["filename"].replace("|", "/"), *cells]) + " |")
    return "\n".join(lines)


def to_visual(t: dict) -> dict:
    return {"kind": "extraction", "title": "Table from your documents", "verified": True, "dropped": 0, **t}


