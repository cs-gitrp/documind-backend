"""
Which score says "this document answers the question" the same way in every language? (services/multilingual.py)

Neither reranker can score non-English passages: the English cross-encoder cut Hindi recall@1 from 0.88 to 0.35
and MultiBERT gave nearly everything 0.999 (evals/multilingual/run.py), and e5's raw cosine shifts with the
language and with English-vs-native questions (calibrate.py: no single threshold works). Relative features may not:
  top      best cosine
  margin   best cosine minus the mean of the next 19 candidates
  z        (best - mean over the whole document) / std over the whole document
Same split as calibrate.py (half the articles = the document; questions about the other half have no answer).
For each feature: the best single threshold over all languages and both question kinds, and how many answerable
questions it keeps and unanswerable ones it drops; then a logistic fit mapping the best feature onto 0..1.

    python -m evals.multilingual.relevance
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evals.multilingual.run import load

HERE = Path(__file__).parent
LANGS = "en,hi,es,de,ar,zh,ru"


def features(sims: np.ndarray) -> dict[str, np.ndarray]:
    s = np.sort(sims, axis=1)[:, ::-1]
    top = s[:, 0]
    return {"top": top, "margin": top - s[:, 1:20].mean(axis=1),
            "z": (top - sims.mean(axis=1)) / np.clip(sims.std(axis=1), 1e-6, None)}


def best_split(a: np.ndarray, u: np.ndarray) -> tuple[float, float, float]:
    grid = np.quantile(np.concatenate([a, u]), np.linspace(0.01, 0.99, 400))
    t = max(grid, key=lambda t: (a >= t).mean() + (u < t).mean())
    return float(t), float((a >= t).mean()), float((u < t).mean())


def main() -> None:
    from services.embeddings import get_multilingual

    e5 = get_multilingual()
    en = load("en")
    feats: dict[str, dict[str, list]] = {}
    per: dict = {}
    for lang in LANGS.split(","):
        df = load(lang)
        contexts = list(dict.fromkeys(df["context"]))
        half = set(contexts[: len(contexts) // 2])
        pv = e5.encode_passages([c for c in contexts if c in half])
        for kind, src in (("same", df), ("cross", en)):
            if lang == "en" and kind == "cross":
                continue
            inside = [i for i in range(len(df)) if df["context"][i] in half][::3]
            outside = [i for i in range(len(df)) if df["context"][i] not in half][::3]
            fa = features(e5.encode_queries([src["question"][i] for i in inside]) @ pv.T)
            fu = features(e5.encode_queries([src["question"][i] for i in outside]) @ pv.T)
            per[f"{lang}.{kind}"] = {k: [round(float(np.median(fa[k])), 3), round(float(np.median(fu[k])), 3)] for k in fa}
            for k in fa:
                feats.setdefault(k, {"a": [], "u": []})
                feats[k]["a"] += list(fa[k])
                feats[k]["u"] += list(fu[k])
            print(lang, kind, per[f"{lang}.{kind}"], flush=True)
    out: dict = {"medians_answerable_vs_not": per, "features": {}}
    for k, v in feats.items():
        t, kept, dropped = best_split(np.array(v["a"]), np.array(v["u"]))
        out["features"][k] = {"threshold": round(t, 4), "answerable_kept": round(kept, 3), "unanswerable_dropped": round(dropped, 3)}
        print(k, out["features"][k])
    best = max(out["features"], key=lambda k: out["features"][k]["answerable_kept"] + out["features"][k]["unanswerable_dropped"])
    x = np.concatenate([feats[best]["a"], feats[best]["u"]])
    y = np.concatenate([np.ones(len(feats[best]["a"])), np.zeros(len(feats[best]["u"]))])
    # logistic fit by gradient descent on standardised x (no scikit-learn needed)
    mu, sd = x.mean(), x.std()
    w, b = 0.0, 0.0
    xs = (x - mu) / sd
    for _ in range(5000):
        p = 1 / (1 + np.exp(-(w * xs + b)))
        w -= 0.5 * float(((p - y) * xs).mean())
        b -= 0.5 * float((p - y).mean())
    out["mapping"] = {"feature": best, "slope": round(w / sd, 4), "intercept": round(b - w * mu / sd, 4)}
    print("mapping", out["mapping"])
    (HERE / "relevance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import config  # noqa: F401

    main()
