"""
"Which deadlines do I have in December and January?", asked of a whole library.

Search can't answer this. No passage looks like the question: the reranker gives a page of exam dates 0.03 and the app
used to conclude that nothing was there. So for questions that collect dates, the passages are found by the dates in
them instead: every passage that gives a date next to a word about something being due, exactly, with no model call.
The answer model then reads those passages and picks the dates that fit.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

MAX_PASSAGES = 10
PER_DOC = 4            # one long document full of dates mustn't push out the others

_NAMES = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
_MONTH = {n: i for i, n in enumerate(_NAMES, 1)} | {n[:3]: i for i, n in enumerate(_NAMES, 1)} | {"sept": 9}
_M = r"(?:" + "|".join(sorted(_MONTH, key=len, reverse=True)) + r")\.?"

_ASKS = re.compile(
    r"\bdeadlines?\b|\b(?:due|important|key|upcoming|coming|exam|submission|renewal|expiry) dates?\b"
    r"|\b(?:what|which|any|every|all|list)\b[^?]{0,40}\bdates\b"
    r"|\b(?:what|anything|everything|something|which)\b[^?]{0,30}\b(?:is|are|'?s|comes?|coming)\s+(?:due|up|upcoming)\b"
    r"|\b(?:what|anything)\b[^?]{0,20}\bdue\b(?=\s*(?:this|next|in|on|by|before|soon|\?|$))"
    r"|\bwhen (?:is|are) (?:everything|anything|things|it all) due\b|\bupcoming\b|\bcoming up\b", re.I)
# asked of the person's own life, where a general web page about "deadlines" would be a wrong answer, not a helpful one
_OWN = re.compile(r"\b(?:i|we|my|our|me|(?-i:us))\b|\b(?:coming up|upcoming)\b(?=\s*(?:[?.!]|$|soon|this|next|deadlines?|dates?|exams?|"
                  r"meetings?|appointments?|bills?|assignments?))|\b(?:everything|anything)\b"
                  r"|\b(?:this|next) (?:week|month)\b", re.I)
_MINE = re.compile(r"\b(?:my|our) (?:deadlines?|exams?|due dates?|appointments?|meetings?|bills?|assignments?|to-?dos?|schedule)\b", re.I)

_DATES = [
    (re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?({_M})(?=\W|$)", re.I), "name"),                 # 18 December
    (re.compile(rf"\b({_M})\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?!\d)", re.I), "name"),                           # December 18
    (re.compile(rf"\b(?:by|before|until|in|of|each|every|from|to|through|late|early|mid)[ -](?:late |early |mid-?)?({_M})(?=\W|$)", re.I), "name"),
    (re.compile(r"\b\d{4}-(\d{2})-\d{2}\b"), "iso"),                                                         # 2026-12-18
    (re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.]\d{2,4}\b"), "slash"),                                        # 18/12/2026 or 12/18/2026
]
_DUE = re.compile(
    r"\b(?:by|before|until|no later than|due|deadlines?|hand(?:ed)? in|submit\w*|submission|exams?|quiz\w*|tests?|meetings?|launch\w*|"
    r"renew\w*|expir\w*|ends?|ended|ending|starts?|report back|appointments?|pay(?:ment|ments|able)?|return\w*|must|delivery|"
    r"deliver\w*|complete[ds]?|finish\w*|final|moves? to|proof|valid|closes?|closing|reminder|scheduled?|book(?:ed)?)\b", re.I)
# could there be a date at all? ("may" is nearly always the verb: only next to something a date has). Asked of lowercase.
_MAYBE = re.compile(r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b|\bmay\s+\d|\d{4}-\d\d-\d\d|\d[/.]\d{1,2}[/.]\d\d"
                    r"|(?:\d\w*|\b(?:by|before|until|in|of|each|every|from|to|through|late|early|mid))[\s-]+may\b")
NEAR = 110             # characters either side of a date in which a "due" word counts


def wanted(question: str) -> bool:
    """Does it ask for dates to be gathered up (not for one fact)?"""
    return bool(_ASKS.search(question) or _MINE.search(question))


def personal(question: str) -> bool:
    return wanted(question) and bool(_OWN.search(question))


def _months(text: str) -> list[tuple[int, int]]:
    """(position, month) of each date in the text."""
    out = []
    for pattern, kind in _DATES:
        for m in pattern.finditer(text):
            if kind == "name":
                out.append((m.start(), _MONTH[m.group(1).lower().rstrip(".")]))
            else:                                            # 04/01/2026 could be either way round: both months count
                out += [(m.start(), int(g)) for g in m.groups() if 1 <= int(g) <= 12]
    return out


_RANGE = re.compile(rf"\b({_M})(?:\s+\d{{1,2}}(?:st|nd|rd|th)?)?,?(?:\s+\d{{4}})?\s*(?:\bto\b|\bthrough\b|\btill\b|\b(?:and )?until\b|-|\u2013|\u2014)"
                    rf"\s*(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?)?({_M})(?=\W|$)", re.I)
_BETWEEN = re.compile(rf"\bbetween\s+(?:\d{{1,2}}(?:st|nd|rd|th)?\s+)?({_M})\b[^?]{{0,20}}?\band\s+(?:\d{{1,2}}(?:st|nd|rd|th)?\s+)?({_M})(?=\W|$)", re.I)


def months_asked(question: str, today: date | None = None) -> set[int]:
    """The months a question names; empty means any. "May I ..." isn't a month."""
    today = today or date.today()
    out = {_MONTH[w.lower()] for w in re.findall(rf"\b({'|'.join(_MONTH)})\b", question, re.I)
           if not (w.lower() == "may" and w != "May") and not (w == "May" and question.startswith("May"))}
    for a, b in (*_RANGE.findall(question), *_BETWEEN.findall(question)):      # "December to March": the months between too
        first, last = _MONTH[a.lower().rstrip(".")], _MONTH[b.lower().rstrip(".")]
        out |= {(first - 1 + i) % 12 + 1 for i in range((last - first) % 12 + 1)}
    if re.search(r"\bthis month\b", question, re.I):
        out.add(today.month)
    if re.search(r"\bnext month\b", question, re.I):
        out.add(today.month % 12 + 1)
    return out


def score(text: str, months: set[int]) -> int:
    """How many dates about something due this passage gives (in those months, if any are named)."""
    return sum(not months or month in months for _, month in _due(text))


def _due(text: str) -> set[tuple[int, int]]:
    """(about where, month) of each date about something due."""
    if not _MAYBE.search(text.lower()):                              # most passages: the close look below is slow
        return set()
    return {(pos // 12, month) for pos, month in _months(text)      # "Monday 4 January" matches more than one pattern
            if _DUE.search(text[max(0, pos - NEAR):pos + NEAR])}


def find(docs: list, question: str, today: date | None = None) -> list[dict]:
    """The passages across these documents that give dates, most dates first, shaped like search results."""
    from services.index_cache import Meta
    from services.retrieval import _load_index_and_meta

    months, found = months_asked(question, today), []
    for d in docs:
        try:
            _, meta = _load_index_and_meta(d.id)
        except (FileNotFoundError, ValueError, RuntimeError):
            continue
        pages, mine = meta.get("pages") or [], []
        chunks = meta.get("chunks") or []
        due = getattr(meta, "dates", None)
        if due is None:
            due = [_due(text) for text in chunks]
            if isinstance(meta, Meta):
                meta.dates = due
        for i, text in enumerate(chunks):
            n = sum(not months or month in months for _, month in due[i])
            if n:
                mine.append({"chunk": text, "chunk_id": i, "page": pages[i] if i < len(pages) else 1, "doc_id": d.id,
                             "doc_name": d.filename, "dates": n, "rerank_score": 0.0, "rrf_score": 0.0})
        found += sorted(mine, key=lambda c: -c["dates"])[:PER_DOC]
    return sorted(found, key=lambda c: -c["dates"])[:MAX_PASSAGES]


def _when(question: str, today: date) -> str:
    """"next month" spelled out: left to the model, it was read as this month (11 Dec)."""
    said = re.search(r"\b(this|next) (week|month)\b", question, re.I)
    if not said:
        return ""
    ahead = said.group(1).lower() == "next"
    if said.group(2).lower() == "month":
        first = date(today.year + (ahead and today.month == 12), today.month % 12 + 1 if ahead else today.month, 1)
        meant = f"{first:%B %Y}"
    else:
        monday = today - timedelta(days=today.weekday()) + timedelta(days=7 * ahead)
        sunday = monday + timedelta(days=6)
        meant = f"{monday.day} {monday:%B} to {sunday.day} {sunday:%B %Y}"
    return f" \u201c{said.group(0).capitalize()}\u201d means {meant}."


def note(question: str = "", today: date | None = None) -> str:
    """Added to the question for the answer step only."""
    today = today or date.today()
    return (f"\n(Today is {today:%A} {today.day} {today:%B %Y}.{_when(question, today)} These passages were picked because they give dates. List every date in "
            "them that fits the question, soonest first: the date, what it is for, and which document says so. A date with "
            "no year is the next one to come; don't add a weekday the passage doesn't give. Leave out dates that don't fit, and dates that aren't something to do or be ready for.)")
