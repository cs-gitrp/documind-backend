"""
2.1 notebook report (PLAN-2.1 D3): a short report written only from the pins the reader chose.

The pins are the passages (an answer pin is its question and answer; a passage pin is the passage), and the
report goes through services/structured.py: every sentence must cite pin numbers, sentences citing nothing are
dropped, and each remaining sentence is verified against the pins it cites (unsupported ones are dropped too).
The reader's notes steer what the report covers; they are never cited.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from models.database import Pin
from services.injection import sanitize
from services.structured import Cited, StructuredError, generate

PIN_CHARS = 3000          # of each pin's text given to the model
EST_TOKENS = 9000


class ReportError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class Sentence(Cited):
    text: str = Field(description="one sentence of the report, stating only what its cited pins say")


class Section(BaseModel):
    heading: str = Field(description="a short section heading")
    sentences: list[Sentence] = Field(default_factory=list)


class Report(BaseModel):
    title: str = Field(description="a short title for the report")
    sections: list[Section] = Field(default_factory=list, description="2-5 sections")


TASK = """Write a short report from the reader's notebook: the numbered passages are the pins they saved.
Organise it by theme into 2-5 sections of 2-6 sentences each. Every sentence states only what its cited pins say
and cites them; bring pins together where they agree, and say so where they disagree. Don't add an introduction
or conclusion that cites nothing.{title_line}{notes}"""


def _passage(p: Pin) -> dict:
    if p.kind == "answer":
        text = (f"Question: {p.question}\n" if p.question else "") + f"Answer: {p.text}"
    else:
        text = p.text
    return {"chunk": text[:PIN_CHARS], "page": p.page or 0}


def _source(i: int, p: Pin) -> dict:
    return {"n": i, "pin_id": p.id, "kind": p.kind, "doc_name": p.doc_name, "page": p.page, "question": p.question,
            "excerpt": " ".join(p.text.split())[:240]}


_MARKERS = re.compile(r"\s*\[(\d+(\s*,\s*\d+)*)\]")


def _markdown(title: str, sections: list[dict], sources: list[dict]) -> str:
    out = [f"# {title}", ""]
    for s in sections:
        out += [f"## {s['heading']}", ""]
        out.append(" ".join(f"{x['text']} " + "".join(f"[{n}]" for n in x["cites"]) for x in s["sentences"]))
        out.append("")
    out += ["---", "", "**Pins cited**", ""]
    for src in sources:
        where = f"{src['doc_name']}, p. {src['page']}" if src["kind"] == "passage" else f"Answer to “{src['question'] or 'a question'}”"
        out.append(f"{src['n']}. {where}: “{src['excerpt']}”")
    return "\n".join(out).strip() + "\n"


def write(pins: list[Pin], title: str = "") -> dict:
    from services import quota

    if len(pins) < 2:
        raise ReportError(400, "Pick at least two pins to write a report from.")
    if not quota.allow_tokens(EST_TOKENS):
        raise ReportError(429, "Today's free AI capacity is used up. It resets at 00:00 UTC.")
    notes = [f"- pin {i}: {sanitize(p.note)[:300]}" for i, p in enumerate(pins, 1) if p.note]
    task = TASK.format(title_line=f"\nUse this title: {sanitize(title)}." if title else "",
                       notes=("\nThe reader's own notes on some pins (use them to choose what matters; never cite them):\n"
                              + "\n".join(notes)) if notes else "")
    try:
        res = generate(Report, task, [_passage(p) for p in pins], role="answer", temperature=0.2, max_tokens=4000)
    except StructuredError as e:
        raise ReportError(503, f"The report couldn't be written: {e}.") from e

    sections = []
    for s in res.data.sections:
        sentences = [{"text": _MARKERS.sub("", x.text).strip(), "cites": x.cites, "support": x.support}
                     for x in s.sentences if x.text.strip()]
        if sentences:
            sections.append({"heading": s.heading.strip() or "Notes", "sentences": sentences})
    if not sections:
        raise ReportError(422, "Nothing in these pins could be written up with citations. Try pinning more of the text.")
    used = sorted({n for s in sections for x in s["sentences"] for n in x["cites"]})
    sources = [_source(i, p) for i, p in enumerate(pins, 1)]
    final_title = title or res.data.title.strip() or "Notebook report"
    return {
        "title": final_title, "sections": sections, "sources": sources, "models": res.models,
        "stats": {"pins": len(pins), "pins_cited": len(used), "sentences": sum(len(s["sentences"]) for s in sections),
                  "dropped_uncited": res.dropped_uncited, "dropped_unsupported": res.dropped_unsupported,
                  "verified": res.verified},
        "markdown": _markdown(final_title, sections, sources),
    }
