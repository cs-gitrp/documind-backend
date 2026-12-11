"""
Visuals 2 checks on the benchmark-corpus documents (NIST AI RMF, NIST CSF 2.0, Northwind Q3).

  python -m evals.visuals.run diagrams   4 layouts per document + one edit by follow-up: built or not, size,
                                         items left out by the pipeline's own check, and an independent judge
                                         (the "judge" role, a stronger model) on a sample of boxes and links
  python -m evals.visuals.run pages      an explainer and an infographic per document: built or not, facts kept
                                         and left out, the judge on a sample of kept facts, and a lockdown audit of
                                         the final HTML (no external URL anywhere, the CSP and bridge present)

Targets: >= 90% of judged diagram items and page facts supported; every page passes the lockdown audit.
Results: evals/visuals/results.json (merged per part).
"""

from __future__ import annotations

import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results.json"
SAMPLE_DIAGRAM, SAMPLE_PAGE = 6, 8

ASKS = {
    "nist-ai-rmf-1.0.pdf": {
        "layers": "draw the architecture of the AI RMF: its core functions and what each does",
        "tree": "show the AI RMF core functions and their categories as a tree",
        "mindmap": "mind map of the characteristics of trustworthy AI",
        "columns": "compare the Govern and Map functions side by side as a diagram",
        "edit": "add the Measure function and what it covers",
        "pages": ["make me an explainer of the AI RMF core", "create an infographic of trustworthy AI characteristics"],
    },
    "nist-csf-2.0.pdf": {
        "layers": "draw the structure of CSF 2.0: the core, profiles and tiers",
        "tree": "show the CSF 2.0 functions and their categories as a tree",
        "mindmap": "mind map of the Govern function",
        "columns": "compare current and target profiles side by side as a diagram",
        "edit": "add the tiers and what they describe",
        "pages": ["make me an explainer of the CSF 2.0 functions", "create an infographic of CSF profiles and tiers"],
    },
    "northwind-q3-2026.txt": {
        "layers": "draw how Northwind's business is organised: its segments and products",
        "tree": "show Northwind's business segments as a tree",
        "mindmap": "mind map of the risks in the report",
        "columns": "compare Northwind's segments side by side as a diagram",
        "edit": "add the regions and how they performed",
        "pages": ["make me a report page on Northwind's Q3 results", "create an infographic of Northwind's quarter"],
    },
}


def _retrieve(doc: str, question: str) -> list[dict]:
    from routers.chat import VISUAL_TOP_K
    from services.retrieval import retrieve_hybrid
    from services.routing import search_text_for_visual

    q = search_text_for_visual(question)
    return retrieve_hybrid(doc, q, top_k=VISUAL_TOP_K, rerank_query=q)


def _judge_items(items: list[tuple[str, list[int]]], passages: list[dict], k: int, rng) -> list[str]:
    from evals.see.run import judge

    sample = rng.sample(items, min(k, len(items)))
    out = []
    for text, cites in sample:
        v = judge(text, "\n\n".join(passages[c - 1]["chunk"] for c in cites if 1 <= c <= len(passages)))
        out.append(v or "unjudged")
    return out


def _rate(verdicts: list[str]) -> float | None:
    verdicts = [v for v in verdicts if v != "unjudged"]
    return round(sum(v in ("yes", "partial") for v in verdicts) / len(verdicts), 4) if verdicts else None


def _seconds(rows: list[dict]) -> float | None:
    """Median build time; None when calls waited out rate limits or came from saved replies, as in the eval queue."""
    from services import llm_router

    if getattr(llm_router.complete, "_patient", False):
        return None
    return statistics.median([r["secs"] for r in rows if r["built"]] or [0])


def run_diagrams(bench) -> dict:
    from services import visual

    rng = random.Random(0)
    out, all_verdicts = {}, []
    for name, asks in ASKS.items():
        doc = bench.doc_id(name)
        rows = []
        last = None
        for layout in ("layers", "tree", "mindmap", "columns", "edit"):
            q = asks[layout]
            passages = _retrieve(doc, q)
            previous = None
            if layout == "edit" and not last:
                print(name, "edit: no diagram to change", flush=True)          # its own failure is counted above
                continue
            if layout == "edit" and last:
                previous, prev_passages = last
                seen = {p["chunk_id"] for p in prev_passages}
                passages = prev_passages + [p for p in passages if p["chunk_id"] not in seen][: max(0, 10 - len(prev_passages))]
            t0 = time.perf_counter()
            v = visual.build(q, passages, previous=previous)
            secs = round(time.perf_counter() - t0, 1)
            if v is None or v.get("kind") != "diagram":
                rows.append({"ask": layout, "built": False, "secs": secs})
                print(name, layout, "NOT BUILT", flush=True)
                continue
            if layout == "layers":
                last = (v, passages)
            boxes = [b for g in v["groups"] for b in g["boxes"]]
            names = {b["id"]: b["title"] for b in boxes} | {g["id"]: g["title"] for g in v["groups"]}
            items = [(f"{g['title']}: {b['title']}" + (f": {b['detail']}" if b["detail"] else ""), b["cites"]) for g in v["groups"] for b in g["boxes"]]
            items += [(li["says"] or f"{names[li['from']]} {li['label']} {names[li['to']]}", li["cites"]) for li in v["links"]]
            verdicts = _judge_items(items, passages, SAMPLE_DIAGRAM, rng)
            all_verdicts += verdicts
            rows.append({"ask": layout, "built": True, "layout": v["layout"], "groups": len(v["groups"]), "boxes": len(boxes),
                         "links": len(v["links"]), "left_out": v["dropped"], "judged": len(verdicts),
                         "supported": _rate(verdicts), "secs": secs, "revised": bool(v.get("revised"))})
            print(name, rows[-1], flush=True)
        out[name] = rows
    built = [r for rows in out.values() for r in rows]
    out["summary"] = {
        "asked": len(built), "built": sum(r["built"] for r in built),
        "boxes_median": statistics.median([r["boxes"] for r in built if r["built"]] or [0]),
        "links_median": statistics.median([r["links"] for r in built if r["built"]] or [0]),
        "judged": len(all_verdicts), "unjudged": all_verdicts.count("unjudged"), "supported": _rate(all_verdicts),
        "fully_supported": round(sum(v == "yes" for v in all_verdicts) / max(len(all_verdicts) - all_verdicts.count("unjudged"), 1), 4),
        "secs_median": _seconds(built),
    }
    return out


_EXTERNAL = re.compile(r"""(?:src|href|action|srcset|poster)\s*=\s*["']?\s*(?:https?:)?//|url\(\s*["']?\s*(?:https?:)?//|@import""", re.I)


def audit(html: str) -> dict:
    return {"no_external": not _EXTERNAL.search(html), "csp": "default-src 'none'" in html and "connect-src 'none'" in html,
            "bridge": 'id="dm-bridge"' in html, "no_iframe": "<iframe" not in html.lower()}


def run_pages(bench) -> dict:
    from services import page_maker

    rng = random.Random(1)
    out, all_verdicts, audits = {}, [], []
    for name, asks in ASKS.items():
        doc = bench.doc_id(name)
        rows = []
        for q in asks["pages"]:
            params = {"style": page_maker.style_for(q), "topic": q, "language": "en"}
            t0 = time.perf_counter()
            try:
                built = page_maker.build(doc, params, lambda m, pct=None: print(f"  {name}: {m}", flush=True))
            except Exception as e:  # noqa: BLE001 — a failed page is a result, not a crash
                rows.append({"ask": q, "built": False, "error": str(e)[:200], "secs": round(time.perf_counter() - t0, 1)})
                print(name, rows[-1], flush=True)
                continue
            secs = round(time.perf_counter() - t0, 1)
            p = built.payload
            import lxml.html

            tree = lxml.html.document_fromstring(p["html"])
            items = []
            for el in tree.xpath("//*[@data-cite]"):
                for badge in el.xpath(".//*[contains(@class,'dm-cite')]"):
                    badge.drop_tree()
                cites = [int(x) for x in el.get("data-cite").split()]
                items.append((" ".join(el.text_content().split()), cites))
            passages = [{"chunk": c["chunk"]} for c in _page_passages(doc, p["passages"])]
            verdicts = _judge_items(items, passages, SAMPLE_PAGE, rng)
            all_verdicts += verdicts
            a = audit(p["html"])
            audits.append(all(a.values()))
            rows.append({"ask": q, "built": True, "style": p["style"], "title": p["title"], "stats": p["stats"], "kb": round(len(p["html"]) / 1024, 1),
                         "judged": len(verdicts), "supported": _rate(verdicts), "audit": a, "secs": secs, "models": built.models})
            print(name, rows[-1], flush=True)
        out[name] = rows
    pages = [r for rows in out.values() for r in rows]
    ok = [r for r in pages if r["built"]]
    out["summary"] = {
        "asked": len(pages), "built": len(ok),
        "facts_kept_median": statistics.median([r["stats"]["kept"] for r in ok] or [0]),
        "left_out_share": round(sum(r["stats"]["dropped_unsupported"] + r["stats"]["dropped_uncited"] for r in ok)
                                / max(sum(r["stats"]["checked"] + r["stats"]["dropped_uncited"] for r in ok), 1), 4),
        "judged": len(all_verdicts), "unjudged": all_verdicts.count("unjudged"), "supported": _rate(all_verdicts),
        "lockdown_passed": f"{sum(audits)}/{len(audits)}", "secs_median": _seconds(ok),
    }
    return out


def _page_passages(doc: str, refs: list[dict]) -> list[dict]:
    import config
    from services.brief import load_chunks

    by_id = {c["chunk_id"]: c for c in load_chunks(doc, config.INDEX_DIR)}
    return [by_id[r["chunk_id"]] for r in refs if r["chunk_id"] in by_id]


def main() -> None:
    # Order matters: the benchmark module points INDEX_DIR at its own indexes, so it must load before config.
    from evals.benchmark import run as bench  # isort: skip
    import config  # noqa: F401  # isort: skip  (loads .env)

    part = sys.argv[1] if len(sys.argv) > 1 else "diagrams"
    bench.build_indexes()
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    results[part] = run_diagrams(bench) if part == "diagrams" else run_pages(bench)
    results[part]["ran_at"] = time.strftime("%Y-%m-%d %H:%M")
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results[part]["summary"], indent=2))


if __name__ == "__main__":
    main()
