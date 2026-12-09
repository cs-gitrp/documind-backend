"""
2.1 collection map (PLAN-2.1 E1): one concept map across a collection's documents.

Each document's own map (the cached "map" artifact, services/concept_map.py: every concept and link already cited
and verified) is reused, so the collection map costs no extra model calls once its documents are mapped:

1. Concepts are merged across documents: the same normalised name, an acronym and its expansion, or near-identical
   names by embedding (never two names whose numbers differ), as concept_map does within one document.
2. Every citation keeps its document. A concept found in two or more documents is a bridge ("shared"); a link
   found in two or more documents is marked as agreed across them.
3. The merged graph is capped (bridges and well-connected concepts first) and its communities found again.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from services.concept_map import MERGE_SIMILARITY, acronym, normalise

MAX_NODES = 80
MAX_DOCUMENTS = 12          # documents mapped per collection (each map is one document's worth of model calls)


def _numbers(key: str) -> list[str]:
    return re.findall(r"\d+", key)


def merge(maps: list[tuple[str, dict]]) -> dict:
    """[(doc_id, map payload)] -> one graph; nodes and edges carry the documents they come from."""
    nodes: dict[str, dict] = {}
    alias: dict[tuple[str, str], str] = {}          # (doc_id, node id in that doc's map) -> merged key
    for doc_id, g in maps:
        for n in g.get("nodes", []):
            key = normalise(n["label"]) or n["id"]
            m = nodes.setdefault(key, {"id": key, "label": n["label"], "type": n.get("type", "concept"), "descriptions": [],
                                       "cites": [], "docs": [], "mentions": 0, "_names": Counter()})
            m["mentions"] += n.get("mentions", 1)
            m["_names"][n["label"]] += n.get("mentions", 1)
            if doc_id not in m["docs"]:
                m["docs"].append(doc_id)
                m["descriptions"].append({"doc_id": doc_id, "text": n.get("description", ""), "support": n.get("support")})
            m["cites"] += [{"doc_id": doc_id, **c} for c in n.get("cites", [])][:4]
            alias[(doc_id, n["id"])] = key

    def fold(keep: str, gone: str) -> None:
        a, b = nodes[keep], nodes[gone]
        a["mentions"] += b["mentions"]
        a["_names"].update(b["_names"])
        for d in b["docs"]:
            if d not in a["docs"]:
                a["docs"].append(d)
        a["descriptions"] += [x for x in b["descriptions"] if x["doc_id"] not in {y["doc_id"] for y in a["descriptions"]}]
        a["cites"] += [c for c in b["cites"] if c not in a["cites"]]
        del nodes[gone]
        for k, v in alias.items():
            if v == gone:
                alias[k] = keep

    # an acronym and its expansion, across documents ("CSF" / "Cybersecurity Framework" needs 3+ words: see acronym)
    expansions = {acronym(k): k for k in nodes if acronym(k)}
    for k in list(nodes):
        full = expansions.get(k.replace(" ", ""))
        if k in nodes and full and full != k and full in nodes:
            keep, gone = (full, k) if nodes[full]["mentions"] >= nodes[k]["mentions"] else (k, full)
            fold(keep, gone)
    # near-identical names (only across different documents: each document's map already merged its own)
    keys = list(nodes)
    if len(keys) > 1:
        from services.embeddings import get_model

        vecs = get_model().encode([nodes[k]["label"] for k in keys])
        sims = vecs @ vecs.T
        np.fill_diagonal(sims, 0)
        for i, a in enumerate(keys):
            for j in range(i + 1, len(keys)):
                b = keys[j]
                if a not in nodes or b not in nodes or _numbers(a) != _numbers(b) or sims[i, j] < MERGE_SIMILARITY:
                    continue
                if set(nodes[a]["docs"]) & set(nodes[b]["docs"]):
                    continue
                if nodes[a]["mentions"] >= nodes[b]["mentions"]:
                    fold(a, b)
                else:
                    fold(b, a)
                if a not in nodes:
                    break

    edges: dict[tuple[str, str], dict] = {}
    for doc_id, g in maps:
        for e in g.get("edges", []):
            s, t = alias.get((doc_id, e["source"])), alias.get((doc_id, e["target"]))
            if not s or not t or s == t or s not in nodes or t not in nodes:
                continue
            m = edges.setdefault((s, t), {"id": f"{s}->{t}", "source": s, "target": t, "label": e["label"], "docs": [], "cites": []})
            if doc_id not in m["docs"]:
                m["docs"].append(doc_id)
            m["cites"] += [{"doc_id": doc_id, **c} for c in e.get("cites", [])][:3]

    degree: Counter[str] = Counter()
    for s, t in edges:
        degree[s] += 1
        degree[t] += 1
    ranked = sorted(nodes, key=lambda k: (-(len(nodes[k]["docs"]) > 1), -(2 * degree[k] + nodes[k]["mentions"]), k))
    keep = set(ranked[:MAX_NODES])
    kept_edges = [e for (s, t), e in edges.items() if s in keep and t in keep]
    linked = {e["source"] for e in kept_edges} | {e["target"] for e in kept_edges}
    kept = [nodes[k] for k in ranked if k in keep and (k in linked or len(nodes[k]["docs"]) > 1 or nodes[k]["mentions"] >= 2)]

    import networkx as nx
    from networkx.algorithms.community import louvain_communities

    g = nx.Graph()
    g.add_nodes_from(n["id"] for n in kept)
    g.add_edges_from((e["source"], e["target"]) for e in kept_edges)
    communities = sorted(louvain_communities(g, seed=0), key=len, reverse=True) if g.number_of_nodes() else []
    community = {n: i for i, members in enumerate(communities) for n in members}
    for n in kept:
        n["label"] = n.pop("_names").most_common(1)[0][0]
        n["shared"] = len(n["docs"]) > 1
        n["community"] = community.get(n["id"], 0)
        n["degree"] = degree[n["id"]]
        n["cites"] = n["cites"][:8]
    for e in kept_edges:
        e["shared"] = len(e["docs"]) > 1
        e["cites"] = e["cites"][:6]
    return {"nodes": kept, "edges": kept_edges, "communities": len(communities),
            "shared_concepts": sum(n["shared"] for n in kept), "shared_links": sum(e["shared"] for e in kept_edges),
            "total_concepts": len(nodes), "total_links": len(edges)}


def collect(db, collection_id: str, owner: str, start: bool) -> dict:
    """Each document's map state, starting the missing ones when `start`; and the merged map from those ready."""
    import json

    from models.database import DocArtifact
    from services import artifacts, collections

    docs = [d for d in collections.documents(db, collection_id, owner) if d.status == "indexed"][:MAX_DOCUMENTS]
    states, ready = [], []
    for d in docs:
        row = artifacts.find(db, d.id, "map", {})
        if (row is None or row.status == "failed") and start:
            try:
                row = artifacts.request(db, d, "map", {}, client_id=owner, force=row is not None)
            except artifacts.ArtifactError as e:
                states.append({"id": d.id, "filename": d.filename, "status": "failed", "error": str(e)})
                continue
        st = row.status if row else "missing"
        entry = {"id": d.id, "filename": d.filename, "status": "working" if st in ("queued", "running") else st}
        if isinstance(row, DocArtifact) and st in ("queued", "running"):
            entry["progress"] = artifacts.to_dict(row).get("progress")
        if st == "failed":
            entry["error"] = row.error
        states.append(entry)
        if st == "ready" and row.payload:
            ready.append((d.id, json.loads(row.payload)))
    working = any(s["status"] == "working" for s in states)
    graph = merge(ready) if len(ready) >= 1 else None
    status = "empty" if not docs else "working" if working else "ready" if graph else "missing"
    return {"status": status, "documents": states, "map": graph,
            "skipped": max(0, len([d for d in collections.documents(db, collection_id, owner) if d.status == "indexed"]) - MAX_DOCUMENTS)}
