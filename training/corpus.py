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

# name -> (url, what it is). Works of the US Government (not subject to copyright in the US) and
# public-domain books.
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
    # Added 5 Dec 2026: everyday documents (benefits, emergencies, contracts, studies, fiction). M1's first
    # test showed questions about leases, novels and studies taken for small talk: the corpus was all
    # policy, tax and finance.
    "10050-medicare-and-you.pdf": ("https://www.medicare.gov/publications/10050-medicare-and-you.pdf",
                                   "Medicare & You handbook (insurance and benefits, plans, costs)"),
    "are-you-ready-guide.pdf": ("https://www.ready.gov/sites/default/files/2021-11/are-you-ready-guide.pdf",
                                "FEMA Are You Ready? guide (how-to manual, checklists)"),
    "FAR.pdf": ("https://www.acquisition.gov/sites/default/files/current/far/pdf/FAR.pdf",
                "Federal Acquisition Regulation (contracts: clauses, obligations, terms)"),
    "nasa-20170011268.pdf": ("https://ntrs.nasa.gov/api/citations/20170011268/downloads/20170011268.pdf",
                             "NASA study: human-autonomy teaming for flight following (research: participants, results)"),
    "nasa-20170005884.pdf": ("https://ntrs.nasa.gov/api/citations/20170005884/downloads/20170005884.pdf",
                             "NASA study: retinal eccentricity and manual control (research: method, findings)"),
    "nasa-20230014877.pdf": ("https://ntrs.nasa.gov/api/citations/20230014877/downloads/"
                             "AIAA%20SciTech%20-%20Agile%20Teams%20Results_Revised.pdf",
                             "NASA Agile Teams study results (research: survey, outcomes)"),
    # Public-domain novels (Project Gutenberg; only the book text between its START/END markers is used).
    "1342-0.txt": ("https://www.gutenberg.org/files/1342/1342-0.txt", "Pride and Prejudice, Jane Austen (fiction)"),
    "pg1661.txt": ("https://www.gutenberg.org/cache/epub/1661/pg1661.txt",
                   "The Adventures of Sherlock Holmes, Arthur Conan Doyle (fiction)"),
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


def _pages(name: str) -> list[str]:
    """A document's text per page; a .txt book is cut into 3,000-character pages after removing the
    Project Gutenberg header and licence."""
    path = CORPUS / name
    if path.suffix.lower() == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", text)
        end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", text)
        text = text[start.end() if start else 0:end.start() if end else len(text)]
        text = re.sub(r"(?<!\n)\r?\n(?!\r?\n)", " ", text)            # unwrap hard-wrapped lines
        return [text[i:i + 3000] for i in range(0, len(text), 3000)]
    import fitz

    return [page.get_text() for page in fitz.open(path)]


def passages(per_doc: int, seed: int = 0, docs: list[str] | None = None) -> list[dict]:
    """
    Sample `per_doc` prose passages from each training document, chunked exactly like the app
    (RecursiveCharacterTextSplitter, 1024/128). Deterministic for a seed.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=128)
    out = []
    for name in docs or SOURCES:
        chunks = [(i + 1, c) for i, page in enumerate(_pages(name)) for c in splitter.split_text(page)]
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
