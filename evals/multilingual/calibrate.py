"""
How sure is multilingual-e5 that a document answers a question? Its cosine stands in for the reranker's score on
documents that aren't English (services/multilingual.py), so it needs a mapping onto the same 0..1 scale and
thresholds (0.2: nothing relevant; 0.35: look on the web too).

XQuAD's 48 articles are split in half: one half is the "document" (its paragraphs are the passages); questions about
it are answerable, questions about the other half's articles are not (same domain, no answer). For each language,
same-language and English questions: the best passage's cosine for answerable vs unanswerable questions, and for
answerable ones also the cosine of the right paragraph.

    python -m evals.multilingual.calibrate
Results: evals/multilingual/calibration.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evals.multilingual.run import load

HERE = Path(__file__).parent


def pct(xs, ps=(5, 10, 25, 50, 75, 90, 95)):
    return {p: round(float(np.percentile(xs, p)), 3) for p in ps} if len(xs) else {}


def main() -> None:
    from services.embeddings import get_multilingual

    e5 = get_multilingual()
    en = load("en")
    out: dict = {}
    pooled = {"answerable_top": [], "unanswerable_top": []}
    for lang in "en,hi,es,de,ar,zh,ru".split(","):
        df = load(lang)
        contexts = list(dict.fromkeys(df["context"]))
        # paragraphs come in article order: the first half of the paragraphs is the document
        half = set(contexts[: len(contexts) // 2])
        corpus = [c for c in contexts if c in half]
        pv = e5.encode_passages(corpus)
        rows: dict = {}
        for kind, qs_src in (("same", df), ("cross", en)):
            if lang == "en" and kind == "cross":
                continue
            inside = [i for i in range(len(df)) if df["context"][i] in half][::3]
            outside = [i for i in range(len(df)) if df["context"][i] not in half][::3]
            qa = e5.encode_queries([qs_src["question"][i] for i in inside])
            qu = e5.encode_queries([qs_src["question"][i] for i in outside])
            sa, su = qa @ pv.T, qu @ pv.T
            cidx = {c: j for j, c in enumerate(corpus)}
            gold = [float(sa[k, cidx[df["context"][i]]]) for k, i in enumerate(inside)]
            rows[kind] = {"answerable_top": pct(sa.max(axis=1)), "answerable_gold": pct(gold),
                          "unanswerable_top": pct(su.max(axis=1)), "n": [len(inside), len(outside)]}
            pooled["answerable_top"] += list(sa.max(axis=1))
            pooled["unanswerable_top"] += list(su.max(axis=1))
            print(lang, kind, json.dumps(rows[kind]), flush=True)
        out[lang] = rows
    a, u = np.array(pooled["answerable_top"]), np.array(pooled["unanswerable_top"])
    # the threshold that best separates them, and the share of each side it gets right
    best = max(np.arange(0.70, 0.95, 0.005), key=lambda t: (a >= t).mean() + (u < t).mean())
    out["pooled"] = {"answerable_top": pct(a), "unanswerable_top": pct(u), "best_threshold": round(float(best), 3),
                     "answerable_kept": round(float((a >= best).mean()), 3),
                     "unanswerable_dropped": round(float((u < best).mean()), 3)}
    print("pooled", json.dumps(out["pooled"]))
    (HERE / "calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import config  # noqa: F401

    main()
