"""
Training corpus: public-domain documents that are NOT in the benchmark corpus (evals/benchmark/corpus).

Every model in training/ learns from these and only these; the 54 benchmark questions and their documents
are used once, as a final check. Files are downloaded to TRAINING_CORPUS (default G:/chandan/.cache/
training-corpus, outside the repo) with `python -m training.corpus fetch`.
"""

from __future__ import annotations

import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = Path(os.getenv("TRAINING_CORPUS", "G:/chandan/.cache/training-corpus"))

# name -> (url, what it is). All are works of the US Government (not subject to copyright in the US).
SOURCES: dict[str, tuple[str, str]] = {
    "NIST.CSWP.01162020.pdf": ("https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.01162020.pdf",
                               "NIST Privacy Framework 1.0 (privacy, policy)"),
    "NIST.SP.800-61r3.pdf": ("https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r3.pdf",
                             "NIST SP 800-61r3, incident response (security, procedures)"),
    "p501.pdf": ("https://www.irs.gov/pub/irs-pdf/p501.pdf", "IRS Publication 501, dependents and filing status (tax, rules, numbers)"),
    "p970.pdf": ("https://www.irs.gov/pub/irs-pdf/p970.pdf", "IRS Publication 970, tax benefits for education (tax, tables)"),
    "financial-stability-report-20241122.pdf": (
        "https://www.federalreserve.gov/publications/files/financial-stability-report-20241122.pdf",
        "Federal Reserve Financial Stability Report, Nov 2024 (finance, figures)"),
    "CDOC-110hdoc50.pdf": ("https://www.govinfo.gov/content/pkg/CDOC-110hdoc50/pdf/CDOC-110hdoc50.pdf",
                           "US Constitution, House Doc 110-50 (law)"),
    "20170001761.pdf": ("https://ntrs.nasa.gov/api/citations/20170001761/downloads/20170001761.pdf",
                        "NASA Systems Engineering Handbook rev 2 (engineering, process)"),
}

BENCHMARK_FILES = {p.name for p in (ROOT / "evals" / "benchmark" / "corpus").iterdir()}
assert not BENCHMARK_FILES & set(SOURCES), "a training document is in the benchmark corpus"


def fetch() -> None:
    import urllib.request

    CORPUS.mkdir(parents=True, exist_ok=True)
    for name, (url, _) in SOURCES.items():
        path = CORPUS / name
        if path.exists() and path.stat().st_size > 10_000:
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        path.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        print("fetched", name, path.stat().st_size)


def _prose(chunk: str) -> bool:
    """Real paragraphs, not contents pages, tables of numbers or headers."""
    letters = sum(c.isalpha() for c in chunk)
    words = chunk.split()
    return len(chunk) >= 500 and letters / max(len(chunk), 1) > 0.7 and len(words) > 70 and \
        not re.search(r"\.{5,}", chunk)


def passages(per_doc: int, seed: int = 0, docs: list[str] | None = None) -> list[dict]:
    """
    Sample `per_doc` prose passages from each training document, chunked exactly like the app
    (RecursiveCharacterTextSplitter, 1024/128). Deterministic for a seed.
    """
    import fitz
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=128)
    out = []
    for name in docs or SOURCES:
        pdf = fitz.open(CORPUS / name)
        chunks = [(i + 1, c) for i, page in enumerate(pdf) for c in splitter.split_text(page.get_text())]
        good = [(p, c) for p, c in chunks if _prose(c)]
        rng = random.Random(f"{seed}-{name}")
        for page, chunk in rng.sample(good, min(per_doc, len(good))):
            out.append({"doc": name, "page": page, "text": " ".join(chunk.split())})
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
    else:
        ps = passages(3)
        print(len(ps), "passages, e.g.:", ps[0]["doc"], ps[0]["text"][:300])
