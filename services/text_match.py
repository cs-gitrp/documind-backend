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


def quotes(passage: str, quote: str) -> bool:
    """True if every part of the quote is in the passage (parts: around "...", " | ", bullets, sentence ends)."""
    pieces = [w for part in _PIECES.split(quote) if len(w := _words(part)) >= MIN_WORDS]
    pieces = pieces or [w for w in [_words(quote)] if len(w) >= MIN_WORDS]          # a table row: "12 | 34 | 56"
    if not pieces:
        return False
    words = _words(passage)
    return all(_quoted(piece, words) for piece in pieces)
