"""
D1 Actions and deadlines (PRD D1, TRD §6 D1): the obligations, deadlines and to-dos in a document, as a
checklist that cites its passages, with dated items exportable to a calendar (.ics).

1. Candidates: passages with obligation or deadline language (must, shall, due, no later than, within N days,
   a date...). Only those go to the model, a few at a time, so a long contract costs a few calls.
2. Items through services/structured.py: cited and verified; a due date must appear verbatim in its passage.
3. An item never carries a web or email address: "verify your account at <link>" planted in a document would turn the
   checklist (and the calendar, and connected apps) into a scam's delivery service. Items shaped like one are dropped.
4. Dates normalised in code when unambiguous ("15 June 2026", "June 15, 2026", "2026-06-15"). Relative
   ("within 30 days") and year-less ("by 31 March") dates are flagged, never guessed.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import re
import time
from typing import Literal

from pydantic import BaseModel, Field

from services import artifacts, features, jobs, structured
from services.structured import Cited

logger = logging.getLogger(__name__)
features.register("actions", default=True)

VERSION = "2"            # 2: no links in items, scam-shaped items dropped
WINDOW = 8               # candidate passages per call
MAX_WINDOWS = 10

_CUE = re.compile(
    r"\b(must|shall|is required to|are required to|required|obligat\w+|no later than|deadline|due (on|by|date)?|"
    r"by (the end of )?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*|within \d+ (calendar |business )?"
    r"(days?|weeks?|months?)|on or before|expires?|renew\w*|submit|file (the|a|your)|pay\w* (by|within)|"
    r"notify|action item|to-?do|follow up|will (send|share|review|prepare|deliver)|"
    # "by 4 December", "by Friday", "by the next meeting"; "<someone> will <do something> ... by <when>"
    r"by \d{1,2}(st|nd|rd|th)? (jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*|"
    r"by (monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|next \w+|the next \w+)|"
    r"will \w+\b[^.]{0,80}\bby (the )?(next|end|\d|monday|tuesday|wednesday|thursday|friday))\b",
    re.I,
)


class Item(Cited):
    kind: Literal["obligation", "deadline", "todo"] = Field(
        description="obligation: someone must/shall do something; deadline: something is due at a time; todo: an "
                    "agreed next step or action item")
    text: str = Field(description="what has to be done, one sentence")
    who: str = Field(default="", description="who must do it, as the passage says; empty if not stated")
    due: str = Field(default="", description="when, copied exactly from the passage ('15 June 2026', 'within 30 "
                                             "days'); empty if no time is given")

    def claim(self) -> str:
        return " ".join(x for x in (self.who, self.text, f"({self.due})" if self.due else "") if x)


class Items(BaseModel):
    items: list[Item] = Field(description="every obligation, deadline and to-do these passages state")


TASK = """List the obligations, deadlines and to-dos these passages state: what must or will be done, by whom
and by when. Copy dates and time limits exactly as written. Leave out general descriptions, background and
things that are merely possible or recommended ("may", "should consider")."""

_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                        "september", "october", "november", "december"], 1)}
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"


def normalise_date(text: str) -> tuple[str | None, str]:
    """
    (ISO date or None, status): status is "exact", "relative" (within 30 days), "no_year" (by 31 March) or
    "none". Only an exact day-month-year is turned into a date.
    """
    t = text.lower().replace(",", " ")
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", t)

    def month(name: str) -> int:
        return next(v for k, v in _MONTHS.items() if k.startswith(name[:3]))

    def make(y: int, m: int, d: int) -> str | None:
        try:
            return dt.date(y, m, d).isoformat()
        except ValueError:
            return None

    if (iso := re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", t)):
        d = make(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
        return (d, "exact") if d else (None, "none")
    if (m := re.search(rf"\b(\d{{1,2}})\s+{_MON}\s+(\d{{4}})\b", t)):
        d = make(int(m.group(3)), month(m.group(2)), int(m.group(1)))
        return (d, "exact") if d else (None, "none")
    if (m := re.search(rf"\b{_MON}\s+(\d{{1,2}})\s+(\d{{4}})\b", t)):
        d = make(int(m.group(3)), month(m.group(1)), int(m.group(2)))
        return (d, "exact") if d else (None, "none")
    if re.search(r"\bwithin\b|\bafter\b|\bbefore the\b|\bdays? (of|after|from)\b|\bmonths? (of|after)\b", t):
        return None, "relative"
    if re.search(rf"\b\d{{1,2}}\s+{_MON}\b|\b{_MON}\s+\d{{1,2}}\b", t):
        return None, "no_year"
    return None, "none"


def _due_in_passages(item: Item, window: list[dict]) -> bool:
    if not item.due.strip():
        return True
    cited = " ".join(window[c - 1]["chunk"] for c in item.cites if 1 <= c <= len(window))
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()  # noqa: E731
    return norm(item.due) in norm(cited)


_ADDRESS = re.compile(
    r"https?://\S+|\(link removed\)|\bwww\.\S+|\b[\w.+-]+@[\w-]+(\.[\w-]+)+|"
    r"\b[a-z0-9-]+(\.[a-z0-9-]+)*\.(com|org|net|gov|edu|io|co|app|dev|info|biz|xyz|me|site|online|link|example)\b(/\S*)?", re.I)
_CREDENTIAL = re.compile(r"\b(password|passcode|pin|card|cvv|bank details|payment details|log ?in|sign ?in|credentials?|"
                         r"one-time code|otp|(verify|confirm|unlock|restore|reactivate|validate)\b.{0,40}\b(account|identity|it|access|"
                         r"login|profile|subscription))\b", re.I)
_PRESSURE = re.compile(r"\b(immediately|at once|urgent\w*|right away|asap|within \d+ (hours?|minutes?)|or (lose|be|risk)|locked|"
                       r"suspended|disabled|compromised|deactivated|expire[sd]?|blocked)\b", re.I)
LINK = "(link in the document)"


def _scam_shaped(item: Item, window: list[dict]) -> bool:
    """Asks for a login, password or payment at some address, under pressure; or speaks for DocuMind, which no document
    does. Judged with the sentence it came from, since the model may have dropped the address or the threat."""
    said = f"{item.text} {item.due}"
    words = set(re.findall(r"[a-z]{4,}", said.lower()))
    cited = " ".join(window[c - 1]["chunk"] for c in item.cites if 1 <= c <= len(window))
    source = max(re.split(r"(?<=[.!?])\s+", cited), key=lambda s: len(words & set(re.findall(r"[a-z]{4,}", s.lower()))), default="")
    text = f"{said} {source}"
    if re.search(r"\bdocumind\b", said, re.I) and _CREDENTIAL.search(text):
        return True
    return bool(_CREDENTIAL.search(said) and _ADDRESS.search(text) and _PRESSURE.search(text))


def _without_links(text: str) -> str:
    return re.sub(r"\s+", " ", _ADDRESS.sub(LINK, text)).strip()


def candidates(chunks: list[dict]) -> list[dict]:
    return [c for c in chunks if _CUE.search(c["chunk"])]


RETRY_WAIT = 65          # seconds: free models' per-minute limits clear within a minute


def _read(window: list[dict], tries: int = 2):
    """The items in one part of the document, checked; a part that couldn't be read or checked is tried once more. None
    if it still can't be: "no deadlines" must never mean "the model was busy"."""
    for attempt in range(1, tries + 1):
        try:
            r = structured.generate(Items, TASK, window, role="rewrite", max_tokens=3000)
            if r.verified:                          # a checklist promises its items are in the document
                return r
        except structured.StructuredError as e:
            logger.warning("actions window failed (attempt %d): %s", attempt, e)
        if attempt < tries:
            time.sleep(RETRY_WAIT)
    return None


def build(doc_id: str, report: jobs.Report) -> jobs.BuildOutput:
    import config
    from services.brief import _spread, load_chunks

    chunks = load_chunks(doc_id, config.INDEX_DIR)
    if not chunks:
        raise jobs.UserFacingError("This document has no text to read.")
    cands = candidates(chunks)
    if len(cands) > WINDOW * MAX_WINDOWS:
        cands = _spread(cands, WINDOW * MAX_WINDOWS)
    windows = [cands[i:i + WINDOW] for i in range(0, len(cands), WINDOW)]
    items: list[dict] = []
    stats = {"passages": len(chunks), "candidates": len(cands), "windows": len(windows), "dropped_unsupported": 0,
             "dropped_uncited": 0, "dropped_due_not_in_text": 0, "dropped_suspicious": 0, "windows_unverified": 0}
    models: list[str] = []
    seen: set[str] = set()
    for wi, w in enumerate(windows):
        report(f"Reading part {wi + 1} of {len(windows)}", 5 + 85 * wi / max(len(windows), 1))
        r = _read(w, tries=2 if stats["windows_unverified"] < 2 else 1)      # still busy after two waits: don't wait ten times
        if r is None:
            stats["windows_unverified"] += 1
            continue
        models += r.models
        stats["dropped_unsupported"] += r.dropped_unsupported
        stats["dropped_uncited"] += r.dropped_uncited
        for it in r.data.items:  # type: ignore[attr-defined]
            if not _due_in_passages(it, w):
                stats["dropped_due_not_in_text"] += 1
                continue
            if _scam_shaped(it, w):
                stats["dropped_suspicious"] += 1
                logger.info("actions: left out an item that looks like a scam")
                continue
            it.text, it.who, it.due = _without_links(it.text), _without_links(it.who), _without_links(it.due)
            key = re.sub(r"\W+", " ", f"{it.text} {it.due}".lower()).strip()
            if key in seen:
                continue
            seen.add(key)
            date, status = normalise_date(it.due) if it.due else (None, "none")
            items.append({"id": hashlib.sha1(key.encode()).hexdigest()[:12], "kind": it.kind, "text": it.text.strip(),
                          "who": it.who.strip(), "due": it.due.strip(), "date": date, "date_status": status,
                          "cites": [{"chunk_id": w[c - 1]["chunk_id"], "page": w[c - 1]["page"]} for c in it.cites if 1 <= c <= len(w)],
                          "support": it.support})
    if not items and stats["windows_unverified"] == len(windows) and windows:
        raise jobs.UserFacingError("Could not read the document's actions right now: the free AI models are busy. Try again in a few minutes.")
    items.sort(key=lambda x: (x["date"] is None, x["date"] or "", x["cites"][0]["chunk_id"] if x["cites"] else 0))
    return jobs.BuildOutput(payload={"items": items, "stats": stats}, models=sorted(set(models)))


@artifacts.register("actions", version=VERSION, feature="actions", est_tokens=20000)
def build_actions(doc, params, report):
    return build(doc.id, report)


# ── Calendar export ──────────────────────────────────────────────────────

def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\r\n", "\\n").replace("\n", "\\n")


def _fold(line: str) -> str:
    """RFC 5545: lines longer than 75 octets continue on the next line after CRLF + space."""
    out, cur = [], b""
    for ch in line:
        b = ch.encode("utf-8")
        if len(cur) + len(b) > 75:
            out.append(cur.decode("utf-8"))
            cur = b" " + b
        else:
            cur += b
    out.append(cur.decode("utf-8"))
    return "\r\n".join(out)


def to_ics(filename: str, items: list[dict], passages: dict[int, str]) -> str:
    """One all-day VEVENT per item with an exact date; the description quotes the passage it comes from."""
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//DocuMind//Actions//EN", "CALSCALE:GREGORIAN", "METHOD:PUBLISH",
             f"X-WR-CALNAME:{_escape('DocuMind: ' + filename)}"]
    for it in items:
        if not it.get("date"):
            continue
        day = dt.date.fromisoformat(it["date"])
        quote = _without_links(" ".join(passages.get(c["chunk_id"], "")[:400] for c in it["cites"][:1]))   # calendars make links live
        pages = ", ".join(str(c["page"]) for c in it["cites"])
        desc = f"{it['text']}\n\nFrom {filename}, page {pages}:\n\"{quote.strip()}\""
        summary = (f"{it['who']}: " if it.get("who") else "") + it["text"]
        lines += ["BEGIN:VEVENT", f"UID:{it['id']}@documind", f"DTSTAMP:{stamp}",
                  f"DTSTART;VALUE=DATE:{day.strftime('%Y%m%d')}",
                  f"DTEND;VALUE=DATE:{(day + dt.timedelta(days=1)).strftime('%Y%m%d')}",
                  f"SUMMARY:{_escape(summary[:200])}", f"DESCRIPTION:{_escape(desc)}", "TRANSP:TRANSPARENT", "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(_fold(line) for line in lines) + "\r\n"
