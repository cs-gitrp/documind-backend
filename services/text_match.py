"""
Text matching shared by the agent's self-check and the benchmark: normalisation
that survives PDF line breaks, curly quotes and dash variants, and a quote
search that tolerates a quote straddling a chunk boundary.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher


def normalize(text: str) -> str:
    """Lowercase, unify quotes/dashes, join hyphenated line breaks, collapse whitespace."""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("­", "")                     # soft hyphen
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)    # hyphenated line break
    t = t.translate(str.maketrans({
        "’": "'", "‘": "'", "“": '"', "”": '"',
        # every dash/hyphen variant (models often emit U+2011 non-breaking hyphens)
        "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
        " ": " ", " ": " ",
    }))
    return re.sub(r"\s+", " ", t).strip().lower()


def contains_evidence(chunk: str, evidence: str, min_cover: float = 0.6) -> bool:
    """
    True if the chunk contains the evidence quote. A quote can straddle a chunk
    boundary, so a chunk that holds at least `min_cover` of it contiguously
    also counts.
    """
    c, e = normalize(chunk), normalize(evidence)
    if not e:
        return False
    if e in c:
        return True
    m = SequenceMatcher(None, c, e, autojunk=False).find_longest_match(0, len(c), 0, len(e))
    return m.size >= max(20, int(len(e) * min_cover))


# ── Quotes ───────────────────────────────────────────────────────────────
# Does this quote really come from this passage? Used to check an LLM's evidence, so it must not fail a true quote over
# what PDF extraction did to the passage ("presenta- tion", "or 2. attend"), nor pass a quote with a changed number or "not".

_BROKEN_WORD = re.compile(r"(?<=[^\W\d_])-\s*(?=[^\W\d_])")             # "presenta- tion", and "self-employed" alike
_WORD = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:'[^\W\d_]+)*")
_PIECES = re.compile(r"\.{2,}|…|\s\|\s|[•▪●◦*\n]|(?<=[.;!?])\s+")
_DECISIVE = re.compile(r"\d.*|no|not|never|none|nor|neither|without|except|unless|cannot|only|\w+n't")
MIN_WORDS, QUOTED_SHARE = 3, 0.9


def _words(text: str) -> list[str]:
    return _WORD.findall(_BROKEN_WORD.sub("", normalize(text)))


def _quoted(words: list[str], passage: list[str]) -> bool:
    """The words appear in order and close together. A few may be missing on either side (a list number, a footnote
    mark), but never one that changes the meaning: a number or a negation."""
    n = len(words)
    if any(passage[i:i + n] == words for i in range(len(passage) - n + 1)):
        return True
    for first in (i for i, w in enumerate(passage) if w in words[:2]):
        window = passage[first:first + n + max(2, n // 4)]
        blocks = SequenceMatcher(None, window, words, autojunk=False).get_matching_blocks()
        if sum(b.size for b in blocks) < QUOTED_SHARE * n:
            continue
        used = [b for b in blocks if b.size]
        in_window = {i for b in used for i in range(b.a, b.a + b.size)}
        in_quote = {i for b in used for i in range(b.b, b.b + b.size)}
        left_out = [window[i] for i in range(used[0].a, used[-1].a + used[-1].size) if i not in in_window]
        made_up = [w for i, w in enumerate(words) if i not in in_quote]
        swapped = any(op == "replace" for op, *_ in SequenceMatcher(None, window[used[0].a:used[-1].a + used[-1].size], words,
                                                                    autojunk=False).get_opcodes())
        # A lone list number in the passage ("or 2. attend ...") is layout, not content.
        if not swapped and not any(_DECISIVE.fullmatch(w) for w in made_up) and not any(
                _DECISIVE.fullmatch(w) and not re.fullmatch(r"\d{1,2}", w) for w in left_out):
            return True
    return False


# What a model writes around its quote: where it found it, "(Passage 4)", and quotation marks with words of its own beside
_POINTER = re.compile(r"[(\[【][^()\[\]【】]{0,40}\b(?:passages?|pages?|pp?\.)\s*\d[^()\[\]【】]{0,40}[)\]】]", re.I)
_MARKED = re.compile(r"[\"“„«]([^\"“”„«»]+)[\"”“»]")
MIN_MARKED = 5          # words between quotation marks, all together; the prompts ask for 5 to 30


def quoted_part(passage: str, quote: str) -> str | None:
    """The quote without what the model says about it: where it stands, or its own words beside the quotation marks.
    None when a part of it (parts: around "...", " | ", bullets, sentence ends) isn't in the passage."""
    words = _words(passage)
    if _all_quoted(quote, words):
        return quote
    bare = " ".join(_POINTER.sub(" ", quote).split())
    if bare != " ".join(quote.split()) and _all_quoted(bare, words):
        return bare.strip(' "“”„«»')
    marked = [m.strip() for m in _MARKED.findall(bare) if len(_words(m)) >= MIN_WORDS]
    if sum(len(_words(m)) for m in marked) >= MIN_MARKED and all(_all_quoted(m, words) for m in marked):
        return " … ".join(marked)
    return None


def _all_quoted(quote: str, passage: list[str]) -> bool:
    pieces = [w for part in _PIECES.split(quote) if len(w := _words(part)) >= MIN_WORDS]
    pieces = pieces or [w for w in [_words(quote)] if len(w) >= MIN_WORDS]          # a table row: "12 | 34 | 56"
    return bool(pieces) and all(_quoted(piece, passage) for piece in pieces)
