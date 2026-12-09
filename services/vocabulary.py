"""
Document-aware speech recognition (T1, beyond the plan): bias Whisper toward the document's own terms.

The voice eval showed where spoken questions lose accuracy: identifiers. "GOVERN 4.2" became "Govn 4.2",
"AI RMF" became "AIRMF", "SOC 2 Type II" became "SOC II Type Roman II". Retrieval mostly survives that; the
answer step doesn't. Whisper accepts a short text prompt as context, so each voice question about a document
is transcribed with that document's distinctive terms: acronyms, codes ("GV.RR-01", "MEASURE 2.11") and
repeated capitalised names. Built from the indexed text (no LLM call) and cached per document.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from config import INDEX_DIR

MAX_CHARS = 700          # Whisper reads up to ~224 tokens of prompt
MAX_TERMS = 60

# GV.RR-01, PR.AA-04, DE.AE-08, SOC 2, ISO 27001
_CODE = re.compile(r"\b[A-Z]{2,}(?:[.\-][A-Z0-9]{1,6})+\b|\b[A-Z]{2,}\s?\d{1,5}(?:\.\d{1,3})?\b")
# Type II, Phase III (uppercase families like GOVERN 4.2 are matched by _CODE; "Risk 4" is a contents line)
_SECTION = re.compile(r"\b[A-Z][a-z]{2,}\s(?:II|III|IV)\b")
# AI, RMF, NIST, CSF, SCRM (acronyms) and AI RMF (acronym pairs)
_ACRONYM = re.compile(r"\b(?:[A-Z]{2,6}\s)?[A-Z]{2,6}\b")
# Northwind, Atlas, Frankfurt (capitalised words that recur and aren't sentence starts)
_NAME = re.compile(r"(?<=[a-z,;]\s)[A-Z][a-z]{3,}\b")
_STOP = {"The", "This", "That", "These", "Those", "When", "Where", "What", "Which", "With", "From", "Each", "Some",
         "Page", "Continued", "Figure", "Table", "Part", "Section", "Appendix", "Framework", "Risk", "Management",
         "Intelligence", "Artificial", "Cybersecurity", "Organizational", "Subcategories", "Functions", "Function",
         "References", "Profile", "Profiles", "Core", "Target", "Analytics"}
# Document furniture, not things people ask about.
_FURNITURE = re.compile(r"^(Table|Figure|Fig|Page|Part|Section|Appendix|Chapter)\s", re.I)
PER_FAMILY = 4           # "GOVERN 1.1", "GOVERN 1.2", ... : a few examples teach the pattern


def terms_from_text(chunks: list[str]) -> list[str]:
    text = "\n".join(chunks)
    counts: Counter[str] = Counter()
    for pattern, weight in ((_CODE, 3), (_SECTION, 3), (_ACRONYM, 2), (_NAME, 1)):
        for m in pattern.finditer(text):
            term = " ".join(m.group(0).split())
            if term in _STOP or len(term) < 2:
                continue
            counts[term] += weight
    # Keep terms seen at least twice (one-offs are noise), most frequent first, no duplicates by case, no
    # document furniture, and at most a few examples per code family.
    seen, out = set(), []
    families: Counter[str] = Counter()
    for term, n in counts.most_common():
        key = term.lower()
        family = re.split(r"[\s.\-]", term)[0].upper() if re.search(r"\d", term) else key
        if n < 2 or key in seen or _FURNITURE.match(term) or families[family] >= PER_FAMILY:
            continue
        seen.add(key)
        families[family] += 1
        out.append(term)
        if len(out) == MAX_TERMS:
            break
    return out


def prompt_for(title: str, terms: list[str]) -> str:
    head = f"A question about {title}. Terms: "
    body = ""
    for t in terms:
        piece = (", " if body else "") + t
        if len(head) + len(body) + len(piece) > MAX_CHARS:
            break
        body += piece
    return head + body + "."


@lru_cache(maxsize=64)
def document_prompt(doc_id: str, title: str, index_dir: str = str(INDEX_DIR)) -> str | None:
    path = Path(index_dir) / f"{doc_id}_meta.json"
    if not path.exists():
        return None
    chunks = json.loads(path.read_text(encoding="utf-8")).get("chunks") or []
    terms = terms_from_text(chunks)
    return prompt_for(re.sub(r"\.(pdf|docx?|txt|md)$", "", title, flags=re.I), terms) if terms else None
