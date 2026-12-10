"""
S3 Map this document (PRD S3, TRD §6 S3): an interactive concept map where every node and link cites its
passage.

1. Windows: the document is read in windows of ~10 passages (at most MAX_WINDOWS, spread over the whole
   document). The names the entity model (M4) finds in a window are given to the model as hints.
2. Each window yields cited concepts (name, kind, one-sentence description) and links ("A requires B").
   Everything goes through services/structured.py: uncited items are dropped, and every concept description
   and link is checked against its passages (the trained verifier M2 first, the LLM only when it is unsure);
   unsupported ones are dropped.
3. Concepts are merged across windows (normalised name, then embedding similarity), links re-attached to the
   merged concepts, communities found with Louvain (they colour the map), and the map capped at MAX_NODES.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field

from services import artifacts, features, jobs, structured
from services.structured import Cited

logger = logging.getLogger(__name__)
features.register("concept_map", default=True)

VERSION = "2"          # bump when the output changes, so cached maps regenerate
WINDOW = 10            # passages per window
MAX_WINDOWS = 12       # LLM calls per map (free-tier budget); long documents are sampled evenly
MAX_NODES = 60
MERGE_SIMILARITY = 0.9

Kind = Literal["concept", "process", "organization", "person", "role", "product", "place", "document", "metric", "event"]


class Concept(Cited):
    name: str = Field(description="1-5 words, as the passages write it")
    kind: Kind
    description: str = Field(description="one sentence from the passages saying what it is or does")

    def claim(self) -> str:
        return f"{self.name}: {self.description}"


class Link(Cited):
    source: str = Field(description="name of a concept in this list")
    target: str = Field(description="name of another concept in this list")
    label: str = Field(description="short verb phrase from source to target, e.g. 'is part of', 'requires', 'reports to'")

    def claim(self) -> str:
        return f"{self.source} {self.label} {self.target}"


class MapPart(BaseModel):
    concepts: list[Concept] = Field(description="up to 12 of the most important concepts in these passages")
    links: list[Link] = Field(description="up to 15 relationships between those concepts that the passages state")


TASK = """Map the key ideas in these passages for a concept map of the document.
- concepts: the most important things the passages discuss: named things (organisations, people, products,
  places, documents, events), named measures ("net revenue retention", "gross margin") and the central ideas,
  processes and roles. Use the passages' own names. {hints}
  A number, amount, percentage or date is NOT a concept: put it in a description or a link label instead.
  description: what it is or does according to the passages, in one sentence; never just its name.
- links: relationships the passages actually state between two of your concepts, as a short verb phrase
  (2-5 words: "is part of", "requires", "reached 72% for", "is responsible for", "leads to"). No links the
  passages don't state, and no vague ones ("mentions", "is related to").
Skip page furniture (headings, figure numbers, page numbers), front matter (authors, officials, acknowledgements,
publication details) and generic words ("information", "process")."""

# Links that say nothing about how two concepts relate.
VAGUE_LINKS = re.compile(r"^(mentions?|is mentioned (in|by)|(is )?related to|relates to|(is )?associated with|"
                         r"refers to|is linked to|has|includes? reference to)$", re.I)

# Entity types worth suggesting as concepts (numbers and dates go into descriptions instead).
HINT_LABELS = {"person", "organization", "product", "location", "law or regulation", "standard or framework", "event"}


def normalise(name: str) -> str:
    n = re.sub(r"^(the|a|an)\s+", "", name.strip().lower())
    n = re.sub(r"[^\w\s]", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    n = re.sub(r"(?<=\w) function$", "", n)              # "Measure function" ~ "MEASURE"
    return re.sub(r"(?<=[a-z]{3})s$", "", n)            # "risks" ~ "risk"


def acronym(key: str) -> str | None:
    """'artificial intelligence risk management framework' -> 'airmf' (matches 'ai rmf' without spaces)."""
    words = [w for w in key.split() if w not in ("of", "and", "for", "the", "on", "in")]
    return "".join(w[0] for w in words) if len(words) >= 3 else None


def _windows(chunks: list[dict]) -> list[list[dict]]:
    groups = [chunks[i:i + WINDOW] for i in range(0, len(chunks), WINDOW)]
    if len(groups) <= MAX_WINDOWS:
        return groups
    step = len(groups) / MAX_WINDOWS
    return [groups[int(i * step)] for i in range(MAX_WINDOWS)]


def _hints(window: list[dict]) -> str:
    from services import entities

    model = entities.get_model()
    if model is None:
        return ""
    names: Counter[str] = Counter()
    for c in window:
        for e in model.extract(c["chunk"]):
            if e.label in HINT_LABELS:
                names[e.text] += 1
    top = [n for n, _ in names.most_common(15)]
    return f"Names found in these passages (use the important ones): {', '.join(top)}." if top else ""


def _merge(concepts: list[tuple[Concept, list[dict]]]) -> tuple[dict[str, dict], dict[str, str]]:
    """Merge concepts by normalised name, then by embedding similarity. Returns nodes and name -> node id."""
    nodes: dict[str, dict] = {}
    alias: dict[str, str] = {}
    for c, cites in concepts:
        key = normalise(c.name)
        if not key:
            continue
        node = nodes.setdefault(key, {"id": key, "label": c.name, "type": c.kind, "description": c.description,
                                      "cites": [], "support": c.support, "mentions": 0, "_names": Counter()})
        node["mentions"] += 1
        node["_names"][c.name] += 1
        for ref in cites:
            if ref not in node["cites"]:
                node["cites"].append(ref)
        alias[key] = key
    # An acronym and its expansion are one concept ("AI RMF" / "Artificial Intelligence Risk Management Framework").
    expansions = {acronym(k): k for k in nodes if acronym(k)}
    for k in list(nodes):
        full = expansions.get(k.replace(" ", ""))
        if full and full != k and full in nodes:
            keep, gone = (full, k) if nodes[full]["mentions"] >= nodes[k]["mentions"] else (k, full)
            nodes[keep]["mentions"] += nodes[gone]["mentions"]
            nodes[keep]["_names"].update(nodes[gone]["_names"])
            nodes[keep]["cites"] += [r for r in nodes[gone]["cites"] if r not in nodes[keep]["cites"]]
            del nodes[gone]
            for a, target in alias.items():
                if target == gone:
                    alias[a] = keep
    # Near-duplicates across windows (embedding similarity; names with different numbers never merge).
    keys = list(nodes)
    if len(keys) > 1:
        from services.embeddings import get_model

        vecs = get_model().encode([nodes[k]["label"] for k in keys])
        sims = vecs @ vecs.T
        for i, a in enumerate(keys):
            if alias[a] != a:
                continue
            for j in range(i + 1, len(keys)):
                b = keys[j]
                # "GOVERN 1" / "GOVERN 2", "Q3 revenue" / "Q4 revenue" embed almost identically: names whose
                # numbers differ are different things.
                if re.findall(r"\d+", a) != re.findall(r"\d+", b):
                    continue
                if alias[b] == b and sims[i, j] >= MERGE_SIMILARITY:
                    alias[b] = a
                    keep, gone = nodes[a], nodes[b]
                    keep["mentions"] += gone["mentions"]
                    keep["_names"].update(gone["_names"])
                    keep["cites"] += [r for r in gone["cites"] if r not in keep["cites"]]
        for b in [k for k in keys if alias[k] != k]:
            del nodes[b]
    for n in nodes.values():
        n["label"] = n.pop("_names").most_common(1)[0][0]
        n["cites"] = n["cites"][:6]
    return nodes, alias


def assemble(parts: list[tuple[MapPart, list[dict]]]) -> dict:
    """Windows' verified concepts and links -> one capped graph with communities."""
    concepts = [(c, [{"chunk_id": w[i - 1]["chunk_id"], "page": w[i - 1]["page"]} for i in c.cites if 1 <= i <= len(w)])
                for part, w in parts for c in part.concepts]
    nodes, alias = _merge(concepts)

    def node_of(name: str) -> str | None:
        key = normalise(name)
        seen = set()
        while key in alias and alias[key] != key and key not in seen:     # merges can chain
            seen.add(key)
            key = alias[key]
        return key if key in nodes else None

    edges: dict[tuple[str, str], dict] = {}
    for part, w in parts:
        for link in part.links:
            s, t = node_of(link.source), node_of(link.target)
            if not s or not t or s == t or s not in nodes or t not in nodes or VAGUE_LINKS.match(link.label.strip()):
                continue
            cites = [{"chunk_id": w[i - 1]["chunk_id"], "page": w[i - 1]["page"]} for i in link.cites if 1 <= i <= len(w)]
            e = edges.setdefault((s, t), {"id": f"{s}->{t}", "source": s, "target": t, "label": link.label,
                                          "cites": [], "support": link.support})
            e["cites"] += [r for r in cites if r not in e["cites"]]
    # Keep the best-connected and most-mentioned concepts.
    degree: Counter[str] = Counter()
    for s, t in edges:
        degree[s] += 1
        degree[t] += 1
    ranked = sorted(nodes, key=lambda k: (-(2 * degree[k] + nodes[k]["mentions"]), k))
    keep = set(ranked[:MAX_NODES])
    kept_edges = [e for (s, t), e in edges.items() if s in keep and t in keep]
    linked = {e["source"] for e in kept_edges} | {e["target"] for e in kept_edges}
    # An unlinked concept stays only if it is mentioned in several windows.
    kept_nodes = [nodes[k] for k in ranked if k in keep and (k in linked or nodes[k]["mentions"] >= 2)]

    import networkx as nx
    from networkx.algorithms.community import louvain_communities

    g = nx.Graph()
    g.add_nodes_from(n["id"] for n in kept_nodes)
    g.add_edges_from((e["source"], e["target"]) for e in kept_edges)
    communities = sorted(louvain_communities(g, seed=0), key=len, reverse=True) if g.number_of_nodes() else []
    community = {n: i for i, members in enumerate(communities) for n in members}
    for n in kept_nodes:
        n["community"] = community.get(n["id"], 0)
        n["degree"] = degree[n["id"]]
    return {"nodes": kept_nodes, "edges": kept_edges, "communities": len(communities),
            "total_concepts": len(nodes), "total_links": len(edges)}


RETRY_WAIT = 65          # seconds: free models' per-minute limits clear within a minute


def _generate_window(task: str, window: list[dict], wi: int):
    """One window's verified concepts and links; a window that fails (usually every free model busy for a
    minute) is retried once after the per-minute limits clear, instead of leaving that part off the map."""
    import time

    for attempt in (1, 2):
        try:
            r = structured.generate(MapPart, task, window, role="rewrite", max_tokens=3500)
            # The map promises every concept and link was checked: a window the checker couldn't verify
            # (verifier rate-limited) is tried again, and left off the map if it still can't be.
            if r.verified:
                return r
            logger.warning("map window %d unverified (attempt %d)", wi, attempt)
        except structured.StructuredError as e:
            logger.warning("map window %d failed (attempt %d): %s", wi, attempt, e)
        if attempt == 1:
            time.sleep(RETRY_WAIT)
    return None


def build(doc_id: str, report: jobs.Report) -> jobs.BuildOutput:
    import config
    from services.brief import load_chunks

    chunks = load_chunks(doc_id, config.INDEX_DIR)
    if not chunks:
        raise jobs.UserFacingError("This document has no text to map.")
    windows = _windows(chunks)
    parts: list[tuple[MapPart, list[dict]]] = []
    models: list[str] = []
    stats = Counter()
    for wi, w in enumerate(windows):
        report(f"Reading part {wi + 1} of {len(windows)}", 5 + 80 * wi / len(windows))
        hints = _hints(w)
        r = _generate_window(TASK.format(hints=hints), w, wi)
        if r is None:
            stats["windows_failed"] += 1
            continue
        models += r.models
        stats["dropped_uncited"] += r.dropped_uncited
        stats["dropped_unsupported"] += r.dropped_unsupported
        stats["windows_verified"] += int(r.verified)
        parts.append((r.data, w))  # type: ignore[arg-type]
    if not parts:
        raise jobs.UserFacingError("Could not map this document right now. Try again later.")
    report("Connecting the parts", 90)
    graph = assemble(parts)
    graph["stats"] = {"windows": len(windows), "passages": len(chunks), **dict(stats)}
    return jobs.BuildOutput(payload=graph, models=sorted(set(models)))


@artifacts.register("map", version=VERSION, feature="concept_map", est_tokens=40000)
def build_map(doc, params, report):
    return build(doc.id, report)

