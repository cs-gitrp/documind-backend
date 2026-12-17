"""
2.1 step E1: spot-check the collection map's merges (docs/product/PLAN-2.1.md: "100% cited nodes; merges spot-checked").

Reads the ready "map" artifacts of the given documents from the database (DATABASE_URL), merges them with
services/collection_map.py and writes every concept found in two or more documents, with each document's own
description, to spotcheck.md for a person to judge (same thing / different things). Also checks that every node
and link keeps at least one citation.

    python -m evals.collection_map.spotcheck <doc_id> <doc_id> [...] [--write]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", nargs="+")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from models.database import Document, SessionLocal
    from services import artifacts, collection_map

    maps, names = [], {}
    with SessionLocal() as db:
        for d in args.docs:
            doc = db.get(Document, d)
            row = artifacts.find(db, d, "map", {})
            if doc is None or row is None or row.status != "ready":
                raise SystemExit(f"no ready map for {d}")
            names[d] = doc.filename
            maps.append((d, json.loads(row.payload)))
    g = collection_map.merge(maps)
    uncited_nodes = [n["label"] for n in g["nodes"] if not n["cites"]]
    uncited_edges = [e["id"] for e in g["edges"] if not e["cites"]]
    lines = [f"# Collection map merges: {', '.join(names.values())}", "",
             f"{len(g['nodes'])} concepts, {g['shared_concepts']} in two or more documents; {len(g['edges'])} links, "
             f"{g['shared_links']} in two or more documents. Uncited nodes: {len(uncited_nodes)}; uncited links: {len(uncited_edges)}.", "",
             "| Concept | Documents | What each document says | Same thing? |", "|---|---|---|---|"]
    for n in sorted((n for n in g["nodes"] if n["shared"]), key=lambda n: -len(n["docs"])):
        says = "<br>".join(f"**{names[x['doc_id']]}**: {x['text']}" for x in n["descriptions"])
        lines.append(f"| {n['label']} | {len(n['docs'])} | {says} | |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.write:
        (HERE / "spotcheck.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
