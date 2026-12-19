"""
Questions about the documents themselves, in a chat that isn't tied to one document.

Searching passages can't answer "what documents have I uploaded?" (no passage says so, and the web lookup once answered
it with the Library of Congress), nor "summarise this document" (the words match nothing). Three things are worked out
first, with rules and no model call:

  * a listing: "what docs are in the library?" is answered from the library itself;
  * which document is meant: by name ("where does CI stand?" is "CI - Where We Stand.pdf"), by position after a list
    ("the second one"), or by pointing ("this document": the one the last answer cited, else the newest);
  * whether the whole document is asked about ("all the relevant info you can find"), so it's read from end to end (or
    answered from its brief) instead of searched for those words.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

LIST_MODE = "library_list"        # Message.mode of a listing, so "the second one" can refer back to it

_NOUN = r"(?:docs?|documents?|files?|pdfs?|uploads?|papers?)"
_LIBRARY = r"(?:librar(?:y|ies)|collections?|uploaded|uploads|documind|here|do i have|have i|i have|i'?ve|are there|is there|available|you have|(?:can|do) you (?:see|access))"
_LIST = [
    re.compile(rf"\b(?:what|which|list|show|name|tell|give|how many|kaun|konse|kitne|kitni)\b.*\b{_NOUN}\b.*\b{_LIBRARY}\b", re.I),
    re.compile(rf"\b(?:list|show|name|tell me|give me)\b(?: me)?(?: (?:all|every|of|my|the|our|names?))* {_NOUN}\s*[?.!]*$", re.I),
    re.compile(r"\bwhat(?:'?s| is| are| all(?: is)?)?(?: there)?(?: in| inside| on) (?:my|the|this|our) (?:library|collection)\b", re.I),
    re.compile(rf"\b(?:list|show|see) (?:me )?(?:all )?(?:my|the|our) (?:library|collection|uploads|{_NOUN})\b\s*[?.!]*$", re.I),
    re.compile(rf"\b(?:what|which)(?: all)? {_NOUN} (?:do|did|have) (?:i|we|you)\b[^,]{{0,25}}$", re.I),
    re.compile(rf"\b(?:meri|mere|my) (?:library|{_NOUN})\b.*\b(?:kya|kaun|kitne|kitni)\b", re.I),
]
# words that make it a question about what documents say, not which ones there are
_CONTENT = re.compile(r"\b(?:about|say|says|said|mention\w*|contain\w*|relat\w+|compar\w+|differ\w*|discuss\w*|regarding|cover\w*|"
                      r"need\w*|requir\w+|must|should|submit\w*|explain\w*|extract\w*|why|when|who)\b", re.I)
_SUMMARISE_ALL = re.compile(r"\b(?:summar\w+|overview|gist)\b.*\b(?:all|each|every|my|these|the)\b.*\b(?:docs|documents|files|pdfs|papers|uploads|library|collection)\b", re.I)

_POINTING = re.compile(
    rf"\b(?:this|that|the same|the above|these|said)\s+(?:{_NOUN}|page|report|article|text|one)\b"
    r"|\b(?:from|about|in|of|summari[sz]e|explain)\s+(?:it|this|that)\s*(?:[?.!,]|$)", re.I)
_ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5,
             "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "last": -1}
_ORDINAL = re.compile(rf"\b(?:the )?({'|'.join(_ORDINALS)}) (?:one|{_NOUN})\b|\b(?:{_NOUN}|number|no\.?|#) ?(\d{{1,2}})\b", re.I)

_HAS_NOUN = re.compile(rf"\b(?:{_NOUN}|page|report|article|book|letter|contract|policy)\b", re.I)
_WORD = re.compile(r"[^\W_]+", re.U)
_STOP = set("a an and any are as at be by can could did do does for from had has have how i in into is it its let me my of on or our please "
            "so tell than that the their them then there these they this those to us was we were what when where which who why will with "
            "would you your okay ok oh hey".split())
# words too common in file names to identify one
_GENERIC = set("new untitled page pages doc docs document file copy final draft notes note scan pdf txt docx report version img image "
               "photo screenshot click learn content way see".split())
_OVERVIEW = re.compile(r"\b(?:summar\w*|overview|gist|tl;?dr|key points?|main points?|everything|takeaways?|recap|(?:all )?(?:the )?"
                       r"(?:relevant|important|main|key)? ?(?:info|information|details)|about|cover\w*|says?|explain|describe|brief)\b", re.I)
_FILLER = set("summary summarise summarize overview gist tldr key main point points everything takeaway takeaways recap all every relevant "
              "important info information details detail about cover covers covering say says explain describe brief find found give gimme get "
              "show short quick whole entire full complete possible content contents thing things idea ideas bullet much know want need just "
              "also some one out uploaded library".split())


@dataclass
class Focus:
    """Which documents a question is about."""
    docs: list = field(default_factory=list)
    how: str = ""               # name | position | pointing | newest
    overview: bool = False      # the whole document, not a fact in it


def wants_list(query: str) -> bool:
    q = " ".join(query.split())
    if len(q.split()) > 16:
        return False
    if _SUMMARISE_ALL.search(q):
        return True
    return not _CONTENT.search(q) and any(p.search(q) for p in _LIST)


def _stem(w: str) -> str:
    w = w.lower()
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _words(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text) if len(w) > 1 and w.lower() not in _STOP}


def _title(filename: str) -> str:
    return re.sub(r"\.[a-z0-9]{2,4}$", "", filename or "", flags=re.I)


def by_name(query: str, docs: list) -> list:
    """The documents the question names. Cautious: a near miss would hide the rest of the library from the search."""
    said, noun = _words(query), bool(_HAS_NOUN.search(query))
    flat = " ".join(_WORD.findall(query.lower()))
    scored = []
    for d in docs:
        title = " ".join(_WORD.findall(_title(d.filename).lower()))
        if len(title.split()) >= 2 and title in flat:
            scored.append((2.0, d, said & _words(title)))       # the whole title, word for word
            continue
        words = _words(_title(d.filename)) - _GENERIC
        hit = words & said
        share = len(hit) / len(words) if words else 0
        if (len(hit) >= 2 and share >= 0.6) or (noun and ((len(hit) >= 2 and share >= 0.25) or (hit and share >= 0.5))):
            scored.append((share, d, hit))
    if not scored:
        return []
    best, _, best_hit = max(scored, key=lambda x: x[0])
    # "the NIST AI framework and the NIST cybersecurity framework": a second one counts if it explains a word the best doesn't
    return [d for s, d, hit in scored if s >= best - 0.15 or hit - best_hit]


def overview(query: str, docs: list) -> bool:
    """Nothing is asked beyond "tell me about this document"."""
    if not _OVERVIEW.search(query):
        return False
    rest = {w.lower() for w in _WORD.findall(query)} - _STOP - _FILLER - _GENERIC
    rest = {w for w in rest if len(w) > 2 and not w.isdigit()} - {w.lower() for d in docs for w in _WORD.findall(d.filename)}
    return not {w for w in rest if _stem(w) not in _FILLER and w not in {"documents", "pdfs", "files", "article", "paper", "text"}}


def _cited(message) -> list[str]:
    """The document ids an answer leaned on most, best first."""
    try:
        sources = json.loads(message.sources or "[]")
    except ValueError:
        return []
    votes: dict[str, int] = {}
    cited = {int(n) for n in re.findall(r"\[(\d{1,2})\]", message.content or "")}
    for i, s in enumerate(sources if isinstance(sources, list) else [], 1):
        if isinstance(s, dict) and s.get("doc_id"):
            votes[s["doc_id"]] = votes.get(s["doc_id"], 0) + (3 if i in cited else 1)
    return sorted(votes, key=lambda d: -votes[d])


def focus(query: str, rewritten: str, docs: list, answers: list, listed: list | None = None) -> Focus:
    """
    docs: the documents the chat may use, newest first. answers: this chat's earlier assistant messages, newest first.
    listed: the order a listing shows them in (for "the second one"). An empty Focus means: search them all, as usual.
    """
    by_id = {d.id: d for d in docs}
    named = by_name(query, docs)
    if named:
        return Focus(named, "name", len(named) == 1 and overview(query, named))
    m = _ORDINAL.search(query)
    if m and answers and answers[0].mode == LIST_MODE:
        order = listed if listed is not None else docs
        k = _ORDINALS[m.group(1).lower()] if m.group(1) else int(m.group(2))
        if -1 <= k <= len(order) and k:
            return Focus([order[k if k < 0 else k - 1]], "position", overview(query, order) or len(query.split()) <= 6)
    if _POINTING.search(query):
        whole = overview(query, docs)
        for a in answers:
            for doc_id in _cited(a):
                if doc_id in by_id:
                    return Focus([by_id[doc_id]], "pointing", whole)
        named = by_name(rewritten, docs) if rewritten != query else []
        if len(named) == 1:
            return Focus(named, "pointing", whole)
        if docs and whole:
            return Focus([docs[0]], "newest", True)
    return Focus()


def _day(t) -> str:
    return f"{t.day} {t:%b}" if t else ""


def listing(docs: list, samples: list, summaries: dict[str, str], collection: str | None = None) -> str:
    """The library, as an answer."""
    def line(i, d):
        bits = []
        if d.status == "indexed":
            bits.append(f"{d.page_count or 1} page{'s' if (d.page_count or 1) != 1 else ''}")
        else:
            bits.append("still being read" if d.status == "processing" else "couldn't be read")
        if d.upload_date:
            bits.append(f"added {_day(d.upload_date)}")
        name = re.sub(r"([*_`\[\]<>|])", r"\\\1", d.filename)
        out = f"{i}. **{name}** · {' · '.join(bits)}"
        return out + (f"\n   {summaries[d.id]}" if summaries.get(d.id) else "")

    where = "This collection has" if collection else "You have"
    tail = "in it" if collection else "in your library"
    if not docs:
        text = "This collection has no documents yet." if collection else "Your library is empty. Add a document with **Upload**, **Link** or **Drive**."
    else:
        text = f"{where} **{len(docs)} document{'s' if len(docs) != 1 else ''}** {tail}:\n\n" + "\n".join(line(i, d) for i, d in enumerate(docs, 1))
    if samples and not collection:
        names = ", ".join(re.sub(r"([*_`\[\]<>|])", r"\\\1", _title(d.filename)) for d in samples)
        text += f"\n\nThere {'are' if len(samples) > 1 else 'is'} also {len(samples)} sample document{'s' if len(samples) > 1 else ''} to try: {names}."
    if docs:
        text += "\n\nAsk about one by name" + (", or say “the second one”." if len(docs) > 1 else ".")
    return text
