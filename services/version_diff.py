"""
2.1 version compare (PLAN-2.1 C2/C3): what changed between two versions of a document, and whether it matters.

Deterministic first. Both versions are cut into units (headings and sentences, each with its page and the
section it sits under), the unit lists are aligned with difflib, and every difference becomes one change:

    added     a unit only the new version has
    removed   a unit only the old version has
    changed   a unit edited in place (paired by word similarity inside a replaced block)
    moved     the same unit in a different place (optionally edited too)

Each change then gets a category from what the edit touched, read off the words themselves:

    numbers, dates, obligations (shall/must/may/not...), scope (all/only/except...)   -> material
    format (case, punctuation, spacing only)                                          -> never material
    wording (anything else)                                                           -> the model decides

The model (one call per batch, services/versions.py) writes the one-line explanations and judges only the
"wording" and added/removed changes; it can never make a number, date or obligation change immaterial, and
format changes are never sent to it.
"""

from __future__ import annotations

import difflib
import os
import re
from collections import Counter
from dataclasses import dataclass, field

MAX_UNITS = 6000           # per version; longer documents are compared on their first MAX_UNITS units
PAIR_MIN = 0.5             # word similarity for "edited in place" (below: a removal plus an addition)
MOVE_MIN = 0.85            # similarity for "the same unit, elsewhere"
PAIR_BLOCK = 80            # replaced blocks larger than this aren't paired unit by unit (removed + added)

# ── Units ────────────────────────────────────────────────────────────────

_WS = re.compile(r"\s+")
_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", " ": " "})
_SENT_END = re.compile(r"(?<=[.!?;])\s+(?=[\"'(\[]?[A-Z0-9])")
_HEADING = re.compile(
    r"^((section|article|clause|schedule|part|chapter|annex|appendix)\s+[\w.]+|\d+(\.\d+)*\.?\s+\S|[ivxlc]+\.\s+\S)", re.I)
_CAPS = re.compile(r"^[A-Z][A-Z0-9 &/,'-]{3,}$")      # an all-capitals line (case-sensitive on purpose)
_PAGE_NO = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.I)


@dataclass
class Unit:
    text: str
    page: int
    section: str
    norm: str = ""
    key: str = ""             # letters and digits only: equal keys = a format-only difference

    def __post_init__(self) -> None:
        self.norm = _WS.sub(" ", self.text.translate(_QUOTES)).strip().lower()
        self.key = re.sub(r"[^\w]+", "", self.norm)


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 90 or s[-1] in "!?" or s[-1] in ".;,:" and not re.match(r"^\d+(\.\d+)*\.$", s.split()[0]):
        return False
    if _HEADING.match(s) or _CAPS.match(s):
        return len(s.split()) <= 12
    words = s.split()
    return 1 <= len(words) <= 8 and sum(w[:1].isupper() for w in words) >= max(1, len(words) - 1) and not s.endswith(".")


def units(pages: dict[int, str]) -> list[Unit]:
    """Headings and sentences in reading order. Running headers/footers (the same line on 3+ pages) and bare
    page numbers are dropped, so they never show as changes."""
    lines_by_page = {p: [_WS.sub(" ", ln).strip() for ln in (t or "").splitlines()] for p, t in sorted(pages.items())}
    seen_on = Counter(ln.lower() for lines in lines_by_page.values() for ln in set(lines) if ln)
    repeated = {ln for ln, n in seen_on.items() if n >= 3 and len(lines_by_page) >= 3}

    out: list[Unit] = []
    section = ""
    for page, lines in lines_by_page.items():
        para: list[str] = []

        def flush() -> None:
            text = " ".join(para).strip()
            para.clear()
            for s in _SENT_END.split(text):
                s = s.strip()
                if len(re.sub(r"[^\w]", "", s)) >= 2:
                    out.append(Unit(s, page, section))

        for ln in lines:
            if not ln:
                flush()
                continue
            if ln.lower() in repeated or _PAGE_NO.match(ln):
                continue
            if _is_heading(ln):
                flush()
                section = ln
                out.append(Unit(ln, page, section))
                continue
            para.append(ln)
        flush()
        if len(out) >= MAX_UNITS:
            break
    return out[:MAX_UNITS]


# ── Categories ───────────────────────────────────────────────────────────

_MONTHS = r"jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sep(t(ember)?)?|oct(ober)?|nov(ember)?|dec(ember)?"
_DATE = re.compile(
    rf"\b(\d{{1,2}}(st|nd|rd|th)?\s+({_MONTHS})\.?,?\s+\d{{2,4}}|({_MONTHS})\.?\s+\d{{1,2}}(st|nd|rd|th)?,?\s+\d{{2,4}}"
    rf"|({_MONTHS})\.?\s+\d{{4}}|\d{{1,4}}[/-]\d{{1,2}}[/-]\d{{1,4}}|(19|20)\d{{2}}"
    rf"|(monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", re.I)
_NUMBER = re.compile(r"(?<![\w.])[$€£₹]?\d[\d,]*(\.\d+)?\s*(%|percent|per cent|k|m|bn|million|billion|thousand|lakh|crore)?", re.I)
_NUM_WORDS = re.compile(r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|"
                        r"forty|fifty|sixty|ninety|hundred|thousand|million|billion|half|double|twice|triple)\b", re.I)
_OBLIGATION = re.compile(r"\b(shall|must|may|will|should|can|cannot|can't|required|requires?|prohibited|forbidden|"
                         r"permitted|entitled|obliged|obligated|liable|responsible|not|no|never|without|waives?)\b", re.I)
_SCOPE = re.compile(r"\b(all|any|each|every|only|solely|except|excluding|excludes?|including|includes?|unless|"
                    r"within|beyond|at least|at most|up to|no more than|no less than|minimum|maximum|none|either|both)\b", re.I)

MATERIAL_CATEGORIES = ("numbers", "dates", "obligations", "scope")


def _found(pattern: re.Pattern, text: str) -> Counter:
    return Counter(m.group(0).lower().replace(",", "") for m in pattern.finditer(text))


def _numbers(text: str) -> Counter:
    without_dates = _DATE.sub(" ", text)
    return _found(_NUMBER, without_dates) + _found(_NUM_WORDS, without_dates)


def category(old: str | None, new: str | None) -> str:
    """What an edit touched, from the words alone (see the module docstring)."""
    a, b = old or "", new or ""
    if old is not None and new is not None and Unit(a, 0, "").key == Unit(b, 0, "").key:
        return "format"
    if _found(_DATE, a) != _found(_DATE, b):
        return "dates"
    if _numbers(a) != _numbers(b):
        return "numbers"
    if _found(_OBLIGATION, a) != _found(_OBLIGATION, b):
        return "obligations"
    if _found(_SCOPE, a) != _found(_SCOPE, b):
        return "scope"
    return "wording"


# ── Word diff (for highlighting) ─────────────────────────────────────────

def window(old: str | None, new: str | None, limit: int) -> tuple[str | None, str | None]:
    """Both sides cut to about `limit` characters around where they differ (a long sentence edited near its end
    keeps the edit in view), with "…" where text was cut."""
    a, b = old or "", new or ""
    if len(a) <= limit and len(b) <= limit:
        return old, new
    if old is None or new is None:
        side = (a or b)[:limit].rstrip() + "…"
        return (side, None) if old is not None else (None, side)
    start = len(os.path.commonprefix([a, b]))
    end = len(os.path.commonprefix([a[::-1], b[::-1]]))
    span = max(len(a) - end - start, len(b) - end - start, 0)
    pad = max(40, (limit - span) // 2)
    lo = max(0, start - pad)
    lo = a.rfind(" ", 0, lo) + 1 if lo > 0 else 0          # start on a word

    def cut(t: str) -> str:
        hi = min(len(t), max(lo + limit, len(t) - end + pad))
        if hi < len(t):
            sp = t.find(" ", hi)
            hi = sp if sp != -1 else len(t)
        return ("…" if lo > 0 else "") + t[lo:hi] + ("…" if hi < len(t) else "")
    return cut(a), cut(b)


_TOKEN = re.compile(r"[$€£₹]?\d[\d,.]*\d%?|\w+|[^\w\s]+|\s+")   # a number (with its currency) is one token


def word_diff(old: str, new: str) -> list[list[str]]:
    """[[op, text], ...] with op in eq / del / ins, merged into runs."""
    a, b = _TOKEN.findall(old), _TOKEN.findall(new)
    out: list[list[str]] = []

    def push(op: str, text: str) -> None:
        if not text:
            return
        if out and out[-1][0] == op:
            out[-1][1] += text
        else:
            out.append([op, text])

    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            push("eq", "".join(a[i1:i2]))
        else:
            push("del", "".join(a[i1:i2]))
            push("ins", "".join(b[j1:j2]))
    return out


def similarity(a: Unit, b: Unit) -> float:
    return difflib.SequenceMatcher(None, a.norm.split(), b.norm.split(), autojunk=False).ratio()


# ── Alignment ────────────────────────────────────────────────────────────

@dataclass
class Change:
    type: str                       # added / removed / changed / moved
    old: Unit | None
    new: Unit | None
    position: float                 # where it sits in the new version (for ordering)
    category: str = ""
    material: bool | None = None    # None until judged (wording / added / removed without the model)
    explanation: str = ""
    extra: dict = field(default_factory=dict)


def _pair(old: list[Unit], new: list[Unit]) -> list[tuple[int | None, int | None]]:
    """Order-preserving pairing inside a replaced block that maximises total similarity (pairs >= PAIR_MIN)."""
    n, m = len(old), len(new)
    if n * m > PAIR_BLOCK * PAIR_BLOCK:
        return [(i, None) for i in range(n)] + [(None, j) for j in range(m)]
    sim = [[similarity(o, w) for w in new] for o in old]
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            take = sim[i][j] + best[i + 1][j + 1] if sim[i][j] >= PAIR_MIN else -1.0
            best[i][j] = max(take, best[i + 1][j], best[i][j + 1])
    pairs: list[tuple[int | None, int | None]] = []
    i = j = 0
    while i < n and j < m:
        if sim[i][j] >= PAIR_MIN and best[i][j] == sim[i][j] + best[i + 1][j + 1]:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            pairs.append((i, None))
            i += 1
        else:
            pairs.append((None, j))
            j += 1
    pairs += [(k, None) for k in range(i, n)] + [(None, k) for k in range(j, m)]
    return pairs


def diff(old_pages: dict[int, str], new_pages: dict[int, str]) -> list[Change]:
    """Every difference between the two versions, in the new version's reading order, categorised."""
    old, new = units(old_pages), units(new_pages)
    sm = difflib.SequenceMatcher(None, [u.norm for u in old], [u.norm for u in new], autojunk=False)
    changes: list[Change] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        for a, b in _pair(old[i1:i2], new[j1:j2]):
            o = old[i1 + a] if a is not None else None
            w = new[j1 + b] if b is not None else None
            pos = (j1 + b) if b is not None else j1 - 0.5
            changes.append(Change("changed" if o and w else "added" if w else "removed", o, w, pos))

    # A removed unit that reappears elsewhere was moved (and maybe edited), not deleted and rewritten.
    removed = [c for c in changes if c.type == "removed"]
    added = [c for c in changes if c.type == "added"]
    for r in removed:
        best, score = None, MOVE_MIN
        for a in added:
            if a.type != "added":
                continue
            s = 1.0 if a.new.norm == r.old.norm else similarity(r.old, a.new)
            if s >= score:
                best, score = a, s
        if best is not None:
            best.type, best.old = "moved", r.old
            best.extra["edited"] = best.new.norm != r.old.norm
            r.type = "_gone"
    changes = [c for c in changes if c.type != "_gone"]

    for c in changes:
        if c.type == "moved" and not c.extra.get("edited"):
            c.category, c.material = "moved", False
        else:
            c.category = category(c.old.text if c.old else None, c.new.text if c.new else None)
            if c.category == "format":
                c.material = False
            elif c.category in MATERIAL_CATEGORIES:
                c.material = True
    changes.sort(key=lambda c: c.position)
    return changes


# ── Plain explanations (used when the model is unavailable, and as its starting point) ──

def describe(c: Change) -> str:
    if c.type == "moved" and not c.extra.get("edited"):
        return f"Moved from page {c.old.page} to page {c.new.page}."
    if c.type == "added":
        return "New in this version."
    if c.type == "removed":
        return "Removed in this version."
    a, b = c.old.text, c.new.text
    if c.category == "numbers":
        gone, came = _numbers(a) - _numbers(b), _numbers(b) - _numbers(a)
        if gone and came:
            return f"{', '.join(gone)} became {', '.join(came)}."
    if c.category == "dates":
        gone, came = _found(_DATE, a) - _found(_DATE, b), _found(_DATE, b) - _found(_DATE, a)
        if gone and came:
            return f"Date {', '.join(gone)} became {', '.join(came)}."
    if c.category == "obligations":
        gone, came = _found(_OBLIGATION, a) - _found(_OBLIGATION, b), _found(_OBLIGATION, b) - _found(_OBLIGATION, a)
        bits = ([f"“{', '.join(gone)}” removed"] if gone else []) + ([f"“{', '.join(came)}” added"] if came else [])
        return "Obligation wording changed: " + "; ".join(bits) + "."
    if c.category == "scope":
        return "What this covers changed."
    if c.category == "format":
        return "Punctuation, case or spacing only."
    return "Reworded."
