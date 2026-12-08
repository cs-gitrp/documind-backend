"""
S1 document brief: what a reader sees when they open a document (PRD §5.2, TRD §6 S1).

    summary        5-8 sentences, each cited and verified
    key_numbers    label + value, cited; the value must appear character for character in its passage
    outline        headings -> page (from the PDF's own bookmarks when it has them)
    glossary       term + definition from the document, cited and verified (used by U2 later)
    questions      4 starter questions, each checked to retrieve a relevant passage (like follow-ups)

Short documents go to the model in one grounded call. Long ones are read section by section first
(map) and then combined (reduce), so the end of a 100-page report counts as much as its start.
Everything goes through services/structured.py, so nothing uncited or unsupported is shown.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from pydantic import BaseModel, Field

from config import INDEX_DIR, UPLOAD_DIR
from services import artifacts, features, jobs, structured
from services.structured import Cited

logger = logging.getLogger(__name__)
features.register("brief", default=True)

SINGLE_CALL_CHUNKS = 28      # up to here the whole document fits one call (~8k tokens)
MAP_GROUP = 20               # chunks per section in the map step
REDUCE_PASSAGES = 30         # passages the final call sees for a long document
QUESTIONS = 4
VERSION = "2"          # bump when the output changes, so cached briefs regenerate


# ── Schema ───────────────────────────────────────────────────────────────

class Sentence(Cited):
    text: str = Field(description="one sentence of the summary")


class KeyNumber(Cited):
    label: str = Field(description="what the number measures, 2-6 words")
    value: str = Field(description="the number exactly as written in the passage, with its unit")

    def claim(self) -> str:
        return f"{self.label}: {self.value}"


class Term(Cited):
    term: str
    definition: str = Field(description="what the document says it means, one sentence")

    def claim(self) -> str:
        return f"{self.term}: {self.definition}"


class Heading(Cited):
    title: str = Field(description="a section heading or topic, as the document names it")


class Brief(BaseModel):
    title: str = Field(description="the document's title, as it names itself")
    summary: list[Sentence] = Field(description="5-8 sentences: what the document is and its main points")
    key_numbers: list[KeyNumber] = Field(description="up to 10 of the most important numbers, amounts, dates, percentages")
    outline: list[Heading] = Field(description="the main sections in reading order, 4-12 items")
    glossary: list[Term] = Field(description="up to 10 terms a newcomer may not know, defined by the document itself")
    questions: list[str] = Field(description="8 short questions a reader could ask that the passages answer")


class SectionNotes(BaseModel):
    points: list[Sentence] = Field(description="the 3-6 most important points of this section")
    key_numbers: list[KeyNumber] = Field(description="important numbers in this section, up to 5")
    glossary: list[Term] = Field(description="terms this section defines, up to 4")
    headings: list[Heading] = Field(description="section headings found in these passages")


TASK = """Write a brief of this document for someone opening it for the first time.
- summary: 5-8 plain sentences. Start with what the document is (type, who it's from, its purpose), then its main points.
- key_numbers: the numbers a reader most needs (amounts, rates, counts, deadlines, targets). Copy each value exactly as
  written (e.g. "48.2 million dollars", "18 percent"). Skip version numbers, document IDs and page counts.
- outline: the document's main sections in order.
- glossary: only terms the document itself explains.
- questions: questions the passages answer, about substance (findings, numbers, steps, risks), under 14 words.
  Not about the publication itself (its versions, revisions, review schedule, where to download it).
{notes}"""

MAP_TASK = """These passages are one part of a longer document. Note what matters in this part:
its main points, key numbers (copied exactly; skip version numbers, document IDs and page counts), terms it
defines, and any section headings."""


# ── Inputs ───────────────────────────────────────────────────────────────

def load_chunks(doc_id: str, index_dir: str | Path = INDEX_DIR) -> list[dict]:
    with open(Path(index_dir) / f"{doc_id}_meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    pages = meta.get("pages") or [1] * len(meta["chunks"])
    return [{"chunk": c, "page": p, "chunk_id": i} for i, (c, p) in enumerate(zip(meta["chunks"], pages, strict=False))]


def pdf_outline(path: str | None) -> list[dict]:
    """The PDF's own bookmarks (level 1-2), or [] when it has none."""
    if not path or not path.lower().endswith(".pdf") or not os.path.exists(path):
        return []
    try:
        import fitz

        with fitz.open(path) as pdf:
            toc = pdf.get_toc(simple=True)
    except Exception as e:  # noqa: BLE001 — an unreadable outline just means "derive it"
        logger.info("no pdf outline: %s", e)
        return []
    items = [{"title": " ".join(t.split()), "level": lvl, "page": max(1, page)} for lvl, t, page in toc if lvl <= 2 and t.strip()]
    return items[:40]


# ── Build ────────────────────────────────────────────────────────────────

_DIGITS = re.compile(r"\d[\d,.]*")
# Bookkeeping numbers a reader doesn't need, even when the model offers them (it doesn't always follow the prompt).
_FILLER = re.compile(r"(?<![a-z])(version|revision|edition|release number|document (id|number)|publication number|page count|"
                     r"number of pages|isbn|doi|section number|chapter number|page number|clause number)(?![a-z])", re.I)
# Values that only name a part of the document ("MAP 1", "Table 4", "Section 3.2", "Tier 2") are labels, not numbers.
_IDENTIFIER = re.compile(r"^((?i:table|figure|fig\.?|section|appendix|chapter|part|tier|step)|[A-Z]{2,})\s*\d+(\.\d+)*$")
# A bare 1-2 digit value labelled as an index ("Tier number = 1", "example generation = 1.0") is not a key figure;
# "open roles = 11" is, so the label decides.
_BARE_SMALL = re.compile(r"^[0-9]{1,2}([.][0-9]+)?$")
_INDEX_LABEL = re.compile(r"(?<![a-z])(number|tier|level|step|category|categories|example|phase|generation|function|id|table|figure|section|appendix|chapter|page)(?![a-z])", re.I)


def _filler(k: KeyNumber) -> bool:
    value = k.value.strip().rstrip(".,;:")          # "4." is the bare number 4
    bare_index = _BARE_SMALL.match(value) and _INDEX_LABEL.search(k.label)
    return bool(_FILLER.search(k.label) or _IDENTIFIER.match(value) or bare_index)


def _number_in_passage(item: KeyNumber, passages: list[dict]) -> bool:
    """Every digit group of the value must appear in a cited passage (no rounding, no invented figures)."""
    groups = _DIGITS.findall(item.value)
    if not groups:
        return True       # e.g. "Q3" alone is fine; dates written in words too
    texts = " ".join(passages[c - 1]["chunk"] for c in item.cites if 1 <= c <= len(passages)).replace(" ", " ")
    return all(g.rstrip(".,") in texts for g in groups)


def _cites(item: Cited, passages: list[dict]) -> list[dict]:
    return [{"chunk_id": passages[c - 1]["chunk_id"], "page": passages[c - 1]["page"]} for c in item.cites if 1 <= c <= len(passages)]


def _spread(chunks: list[dict], n: int) -> list[dict]:
    if len(chunks) <= n:
        return chunks
    step = len(chunks) / n
    return [chunks[int(i * step)] for i in range(n)]


def build(doc_id: str, filename: str, file_path: str | None, report: jobs.Report,
          index_dir: str | Path = INDEX_DIR) -> jobs.BuildOutput:
    from services.followups import MIN_RERANK
    from services.retrieval import retrieve_hybrid

    chunks = load_chunks(doc_id, index_dir)
    if not chunks:
        raise jobs.UserFacingError("This document has no text to summarise.")
    models: list[str] = []
    notes = ""
    section_items: list[tuple[KeyNumber | Term, list[dict]]] = []

    if len(chunks) <= SINGLE_CALL_CHUNKS:
        passages = chunks
    else:
        groups = [chunks[i:i + MAP_GROUP] for i in range(0, len(chunks), MAP_GROUP)]
        cited_ids: list[int] = []
        lines: list[str] = []
        for gi, group in enumerate(groups):
            report(f"Reading part {gi + 1} of {len(groups)}", 5 + 60 * gi / len(groups))
            try:
                r = structured.generate(SectionNotes, MAP_TASK, group, role="rewrite", verify=False, max_tokens=2500)
            except structured.StructuredError as e:
                logger.warning("brief map step %d failed: %s", gi, e)
                continue
            models += r.models
            n: SectionNotes = r.data  # type: ignore[assignment]
            for p in n.points:
                lines.append(f"- (p.{group[p.cites[0] - 1]['page']}) {p.text}")
            for item in [*n.points, *n.key_numbers, *n.glossary]:
                cited_ids += [group[c - 1]["chunk_id"] for c in item.cites]
            # Terms and numbers found per section; the final call only re-reads ~30 passages, so these
            # top up the glossary and numbers later (after their own verification).
            section_items += [(item, [group[c - 1] for c in item.cites]) for item in [*n.key_numbers, *n.glossary]]
        # The final call reads the passages the sections relied on most, in document order,
        # topped up with an even spread so no part goes unseen.
        ranked = sorted(set(cited_ids), key=lambda i: (-cited_ids.count(i), i))[: REDUCE_PASSAGES - 6]
        chosen = {c["chunk_id"] for c in _spread(chunks, 6)} | set(ranked)
        passages = [c for c in chunks if c["chunk_id"] in chosen][:REDUCE_PASSAGES]
        notes = "\nNotes from reading the whole document section by section (for orientation; cite only passages):\n" + "\n".join(lines[:60])

    report("Writing the brief", 70)
    try:
        result = structured.generate(Brief, TASK.format(notes=notes), passages, role="answer", max_tokens=5000)
    except structured.StructuredError as e:
        raise jobs.UserFacingError(f"Could not write a brief right now ({e}). Try again later.") from e
    models += result.models
    brief: Brief = result.data  # type: ignore[assignment]

    numbers = [k for k in brief.key_numbers if _number_in_passage(k, passages) and not _filler(k)]

    report("Checking the suggested questions", 90)
    questions: list[str] = []
    for q in brief.questions:
        q = " ".join(q.split())
        if not q or len(q) > 140:
            continue
        try:
            hits = retrieve_hybrid(doc_id, q, top_k=1, rerank_query=q)
        except FileNotFoundError:
            break
        if hits and float(hits[0].get("rerank_score", 0)) >= MIN_RERANK:
            questions.append(q if q.endswith("?") else q + "?")
        if len(questions) == QUESTIONS:
            break

    toc = pdf_outline(file_path)
    outline = ([{"title": t["title"], "level": t["level"], "page": t["page"], "source": "bookmarks"} for t in toc] if toc else
               [{"title": h.title, "level": 1, "page": _cites(h, passages)[0]["page"], "source": "derived"}
                for h in brief.outline if h.cites])

    key_numbers = [{"label": k.label, "value": k.value, "cites": _cites(k, passages), "support": k.support} for k in numbers[:10]]
    glossary = [{"term": t.term, "definition": t.definition, "cites": _cites(t, passages), "support": t.support}
                for t in brief.glossary[:10]]
    added = _top_up(key_numbers, glossary, section_items) if section_items else 0

    payload = {
        "title": brief.title.strip() or filename,
        "summary": [{"text": s.text, "cites": _cites(s, passages), "support": s.support} for s in brief.summary],
        "key_numbers": key_numbers,
        "outline": outline,
        "glossary": glossary,
        "questions": questions,
        "stats": {"chunks": len(chunks), "passages_read": len(passages), "map_reduce": len(chunks) > SINGLE_CALL_CHUNKS,
                  "dropped_uncited": result.dropped_uncited, "dropped_unsupported": result.dropped_unsupported,
                  "numbers_dropped": len(brief.key_numbers) - len(numbers), "verified": result.verified,
                  "added_from_sections": added},
    }
    return jobs.BuildOutput(payload=payload, models=sorted(set(models)))


MAX_ITEMS = 10


def _top_up(key_numbers: list[dict], glossary: list[dict], section_items: list[tuple[KeyNumber | Term, list[dict]]]) -> int:
    """
    Fill the numbers and glossary up to MAX_ITEMS from what the section-by-section pass found, after
    verifying those items against their own source passages (one batched check). Duplicates are skipped;
    numbers must still appear verbatim in their passage.
    """
    have_terms = {g["term"].strip().lower() for g in glossary}
    have_values = {k["value"].strip().lower() for k in key_numbers}
    need_terms, need_numbers = MAX_ITEMS - len(glossary), MAX_ITEMS - len(key_numbers)
    picked: list[tuple[KeyNumber | Term, list[dict]]] = []
    for item, sources in section_items:
        if isinstance(item, Term) and need_terms > 0 and item.term.strip().lower() not in have_terms:
            have_terms.add(item.term.strip().lower())
            need_terms -= 1
        elif (isinstance(item, KeyNumber) and need_numbers > 0 and item.value.strip().lower() not in have_values
              and not _filler(item)):
            local = KeyNumber(label=item.label, value=item.value, cites=list(range(1, len(sources) + 1)))
            if not _number_in_passage(local, sources):
                continue
            have_values.add(item.value.strip().lower())
            need_numbers -= 1
        else:
            continue
        picked.append((item, sources))
    if not picked:
        return 0
    pool: list[dict] = []
    for _, sources in picked:
        for s in sources:
            if all(p["chunk_id"] != s["chunk_id"] for p in pool):
                pool.append(s)
    pool = pool[:REDUCE_PASSAGES]
    index = {p["chunk_id"]: i + 1 for i, p in enumerate(pool)}
    checks = [(item.claim(), [index[s["chunk_id"]] for s in sources if s["chunk_id"] in index]) for item, sources in picked]
    labels = structured.verify_statements(checks, pool)
    if labels is None:            # checker unavailable: add nothing unverified
        return 0
    added = 0
    for (item, sources), label in zip(picked, labels, strict=False):
        if label not in ("yes", "partial"):
            continue
        cites = [{"chunk_id": s["chunk_id"], "page": s["page"]} for s in sources]
        if isinstance(item, Term):
            glossary.append({"term": item.term, "definition": item.definition, "cites": cites, "support": label})
        else:
            key_numbers.append({"label": item.label, "value": item.value, "cites": cites, "support": label})
        added += 1
    return added


@artifacts.register("brief", version=VERSION, feature="brief", est_tokens=12000)
def build_brief(doc, params, report):
    path = next((str(p) for p in Path(UPLOAD_DIR).glob(f"{doc.id}.*")), None)
    return build(doc.id, doc.filename, path, report)
