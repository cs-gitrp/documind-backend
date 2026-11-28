"""Shared helpers for the retrieval benchmark: corpus loading and evidence matching."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
DOC_TYPES = {".pdf": "pdf", ".txt": "txt", ".docx": "docx"}


def load_pages(doc: str) -> list[dict]:
    """Pages exactly as the app's ingestion sees them."""
    from services.ingestion import load_document

    path = CORPUS_DIR / doc
    pages, _ = load_document(str(path), DOC_TYPES[path.suffix.lower()])
    return pages


def normalize(text: str) -> str:
    """Lowercase, unify quotes/dashes, join hyphenated line breaks, collapse whitespace."""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("­", "")                     # soft hyphen
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)    # hyphenated line break
    t = t.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))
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


def paired_bootstrap(a: list[float], b: list[float], n: int = 10000, seed: int = 7) -> dict:
    """
    Paired bootstrap of mean(a - b) over the same questions. Returns the mean
    difference and a 95% percentile interval; 'significant' when the interval
    excludes zero. Seeded, so reruns give identical intervals.
    """
    import random

    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and the same length")
    rnd = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    N = len(d)
    means = sorted(sum(d[rnd.randrange(N)] for _ in range(N)) / N for _ in range(n))
    lo, hi = means[int(0.025 * n)], means[int(0.975 * n) - 1]
    return {"mean": round(sum(d) / N, 4), "lo": round(lo, 4), "hi": round(hi, 4), "significant": lo > 0 or hi < 0}
