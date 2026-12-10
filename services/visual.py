"""
S4 Visual answers (PRD S4, TRD §6 S4): "sketch the process" -> a flowchart, "timeline of" -> a timeline,
"compare A and B" / "put it in a table" -> a table.

One validated schema per type, generated from the retrieved passages through services/structured.py, so
every step, event and row cites its passages, uncited items are dropped and the rest is checked against
the text (M2 first, the LLM when unsure). Timeline dates must appear verbatim in their passage. The answer
is sent twice: as a ⟦visual …⟧ marker the web app renders natively (and exports as PNG/SVG/Mermaid), and
as plain Markdown with [n] citations, so history, sharing, printing and Markdown export keep working.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from pydantic import BaseModel, Field

from services import features, structured
from services.structured import Cited

logger = logging.getLogger(__name__)
features.register("visual_answers", default=True)

VisualKind = Literal["flow", "timeline", "table", "chart"]


class Step(Cited):
    id: str = Field(description="short id, e.g. s1")
    text: str = Field(description="the step, at most 12 words")


class Arrow(BaseModel):
    source: str = Field(alias="from", description="id of a step")
    target: str = Field(alias="to", description="id of a step")
    label: str = Field(default="", description="optional condition, e.g. 'if approved'")

    model_config = {"populate_by_name": True}


class Flow(BaseModel):
    title: str
    steps: list[Step] = Field(description="3-12 steps in order")
    arrows: list[Arrow] = Field(description="the order between steps; branches where the passages describe them")


class Event(Cited):
    date: str = Field(description="the date or period exactly as the passage writes it")
    text: str = Field(description="what happened or is due, at most 15 words")

    def claim(self) -> str:
        return f"{self.date}: {self.text}"


class Timeline(BaseModel):
    title: str
    events: list[Event] = Field(description="2-15 dated events in time order")


class Row(Cited):
    cells: list[str]

    def claim(self) -> str:
        return " | ".join(self.cells)


class Table(BaseModel):
    title: str
    columns: list[str] = Field(description="2-5 column headings")
    rows: list[Row] = Field(description="1-15 rows; each cell short")


class Point(Cited):
    label: str = Field(description="the category or period, as the passage writes it")
    value: str = Field(description="the number exactly as the passage writes it, with its unit, e.g. '48.2 million dollars', '61 percent'")

    def claim(self) -> str:
        return f"{self.label}: {self.value}"


class Chart(BaseModel):
    """S5: one measure across categories or periods."""

    title: str
    measure: str = Field(description="what is measured, e.g. 'Revenue'")
    unit: str = Field(description="the unit all values share, e.g. 'million dollars', '%'")
    points: list[Point] = Field(description="2-12 values of the SAME measure and unit, one per category or period")


SCHEMAS: dict[str, type[BaseModel]] = {"flow": Flow, "timeline": Timeline, "table": Table, "chart": Chart}
TASKS = {
    "flow": "Draw the process the user asks about as a flowchart: the steps in order, as the passages describe "
            "them, and arrows between them (with a short condition where the passages give one).",
    "timeline": "Lay out what the user asks about as a timeline: the dated events the passages give, in time order. "
                "Write each date exactly as the passage does.",
    "table": "Answer as a table: choose 2-5 columns that answer the question and one row per item the passages "
             "give. Keep cells short.",
    "chart": "Chart what the user asks about: one measure, with one value per category or period that the passages "
             "state. Copy every number exactly as written. Leave out anything without a stated number; never "
             "estimate or compute values.",
}

_CHART_WORDS = re.compile(r"\b(chart|graph|plot|bar chart|line chart|visuali[sz]e the (numbers|figures|data)|trend of|"
                          r"चार्ट|ग्राफ)\b", re.I)

_FLOW_WORDS = re.compile(r"\b(flow ?chart|flow|process|steps?|procedure|workflow|how (do|does|to)|lifecycle|pipeline|"
                         r"फ्लोचार्ट|प्रक्रिया|steps?)\b", re.I)
_TIME_WORDS = re.compile(r"\b(timeline|chronolog\w*|history|dates?|when|milestones?|schedule|deadlines?|टाइमलाइन|"
                         r"समयरेखा)\b", re.I)


def kind_for(question: str) -> VisualKind:
    """Which visual fits the request: a chart, a timeline, a flowchart, or (comparisons, lists, anything else) a table."""
    if _CHART_WORDS.search(question) and not re.search(r"\b(flow ?chart|org chart)\b", question, re.I):
        return "chart"
    if _TIME_WORDS.search(question):
        return "timeline"
    if _FLOW_WORDS.search(question) and not re.search(r"\b(table|compare|comparison|vs|versus)\b", question, re.I):
        return "flow"
    return "table"


_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _when(date: str) -> tuple[int | None, float]:
    """(year or None, position within the year) from '12 August 2026', 'July', 'Q4 2026', 'end of September'."""
    d = date.lower()
    year = re.search(r"\b(1[89]\d\d|2\d\d\d)\b", d)
    pos = 0.0
    if (q := re.search(r"\bq([1-4])\b", d)):
        pos = (int(q.group(1)) - 1) * 3 + 1.5
    elif (m := re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", d)):
        pos = _MONTHS[m.group(1)]
        if (day := re.search(r"\b([0-3]?\d)(st|nd|rd|th)?\b(?!\d)", d.replace(year.group(0), "") if year else d)):
            pos += min(int(day.group(1)), 31) / 32
        elif re.search(r"\bend of\b|\blate\b", d):
            pos += 0.9
    return (int(year.group(1)) if year else None), pos


def chronological(events: list[Event]) -> list[Event]:
    """Events in time order (the model doesn't reliably keep it). A date without a year ('July') takes the
    year most events share; undated phrases keep their place relative to each other."""
    whens = [_when(e.date) for e in events]
    years = [y for y, _ in whens if y]
    common = max(set(years), key=years.count) if years else 0
    keyed = [((y or common), pos, i) for i, (y, pos) in enumerate(whens)]
    return [events[i] for *_, i in sorted(keyed)]


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def number_in_passages(value: str, cites: list[int], passages: list[dict]) -> float | None:
    """The value's number if it is written in a cited passage (digits compared as written, commas ignored);
    None otherwise. A string check, not a model: an invented or computed number never reaches a chart."""
    m = _NUMBER.search(value)
    if not m:
        return None
    digits = m.group(0).replace(",", "")
    cited = " ".join(passages[c - 1]["chunk"] for c in cites if 1 <= c <= len(passages))
    found = {n.replace(",", "") for n in _NUMBER.findall(cited)}
    return float(digits) if digits in found else None


def _scale(value: str) -> str:
    """'48.2 million dollars' -> 'million': values on different scales can't share one axis."""
    m = re.search(r"\b(thousand|million|billion|trillion|crore|lakh|k|m|bn)\b", value.lower())
    return m.group(1) if m else ""


def _date_in_passages(event: Event, passages: list[dict]) -> bool:
    cited = " ".join(passages[c - 1]["chunk"] for c in event.cites if 1 <= c <= len(passages))
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()  # noqa: E731
    return bool(event.date.strip()) and norm(event.date) in norm(cited)


def build(question: str, passages: list[dict], language_rule: str = "") -> dict | None:
    """
    {"kind", "title", ...items with cites as passage numbers..., "markdown"} or None (nothing usable: the
    caller answers in text instead). `passages` are the retrieved chunks in citation order.
    """
    kind = kind_for(question)
    task = f"{TASKS[kind]}\n\nThe user asked: {question}" + (f"\n{language_rule}" if language_rule else "")
    try:
        r = structured.generate(SCHEMAS[kind], task, passages, role="answer", max_tokens=3000)
    except structured.StructuredError as e:
        logger.warning("visual answer failed, answering in text: %s", e)
        return None
    data = r.data
    out: dict = {"kind": kind, "title": data.title.strip(), "verified": r.verified,
                 "dropped": r.dropped_uncited + r.dropped_unsupported}
    if kind == "flow":
        steps = [s for s in data.steps if s.text.strip()]
        ids = {s.id for s in steps}
        arrows = [a for a in data.arrows if a.source in ids and a.target in ids and a.source != a.target]
        if len(steps) < 2:
            return None
        if not arrows:                                  # no arrows given: the steps' order
            arrows = [Arrow(source=a.id, target=b.id) for a, b in zip(steps, steps[1:], strict=False)]
        out["steps"] = [{"id": s.id, "text": s.text, "cites": s.cites, "support": s.support} for s in steps]
        out["arrows"] = [{"from": a.source, "to": a.target, "label": a.label} for a in arrows]
    elif kind == "timeline":
        events = [e for e in data.events if _date_in_passages(e, passages)]
        out["dropped"] += len(data.events) - len(events)
        if len(events) < 2:
            return None
        out["events"] = [{"date": e.date, "text": e.text, "cites": e.cites, "support": e.support}
                         for e in chronological(events)]
    elif kind == "chart":
        points = [(p, number_in_passages(p.value, p.cites, passages)) for p in data.points]
        kept = [(p, n) for p, n in points if n is not None]
        scales = {_scale(p.value) for p, _ in kept}
        out["dropped"] += len(points) - len(kept)
        if len(kept) < 2 or len(scales) > 1:          # nothing to compare, or mixed scales on one axis
            return None
        periods = all(_when(p.label)[0] or _when(p.label)[1] for p, _ in kept)
        if periods:
            order = sorted(range(len(kept)), key=lambda i: (_when(kept[i][0].label)[0] or 0, _when(kept[i][0].label)[1], i))
            kept = [kept[i] for i in order]
        out.update(chart="line" if periods else "bar", measure=data.measure.strip(), unit=data.unit.strip(),
                   points=[{"label": p.label, "value": n, "text": p.value, "cites": p.cites, "support": p.support}
                           for p, n in kept])
    else:
        cols = [c.strip() for c in data.columns if c.strip()][:5]
        rows = [r_ for r_ in data.rows if len(r_.cells) == len(cols)]
        out["dropped"] += len(data.rows) - len(rows)
        if len(cols) < 2 or not rows:
            return None
        out["columns"] = cols
        out["rows"] = [{"cells": r_.cells, "cites": r_.cites, "support": r_.support} for r_ in rows]
    out["markdown"] = markdown(out)
    return out


def _marks(cites: list[int]) -> str:
    return "".join(f"[{c}]" for c in cites)


def markdown(v: dict) -> str:
    """The same answer as text with [n] citations (history, sharing, printing, Markdown export)."""
    lines = [f"**{v['title']}**", ""]
    if v["kind"] == "flow":
        for i, s in enumerate(v["steps"], 1):
            lines.append(f"{i}. {s['text']} {_marks(s['cites'])}".rstrip())
        branches = [a for a in v["arrows"] if a.get("label")]
        if branches:
            text = {s["id"]: s["text"] for s in v["steps"]}
            lines += ["", *[f"- {text[a['from']]} → {text[a['to']]} ({a['label']})" for a in branches]]
    elif v["kind"] == "timeline":
        lines += [f"- **{e['date']}**: {e['text']} {_marks(e['cites'])}".rstrip() for e in v["events"]]
    elif v["kind"] == "chart":
        lines += [f"| {v['measure'] or 'Item'} | Value |", "|---|---|"]
        lines += [f"| {p['label']} | {p['text']} {_marks(p['cites'])} |".replace("  |", " |") for p in v["points"]]
    else:
        lines.append("| " + " | ".join(v["columns"]) + " |")
        lines.append("|" + "---|" * len(v["columns"]))
        for r in v["rows"]:
            cells = list(r["cells"])
            cells[-1] = f"{cells[-1]} {_marks(r['cites'])}".rstrip()
            lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    return "\n".join(lines)
