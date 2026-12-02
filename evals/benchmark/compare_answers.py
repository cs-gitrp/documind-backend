"""
Agent vs single-pass RAG, question by question.

    python -m evals.benchmark.compare_answers            # print
    python -m evals.benchmark.compare_answers --write    # + answers-compare.json, ANSWERS.md section

Both runs answer the same 54 questions over the same indexes, judged by the same model
(see answers.py). Differences are paired per question and bootstrapped (10,000
resamples, seeded), so a gap only counts as real when its 95% CI excludes zero.
Metrics only compare questions where both runs have a value (e.g. groundedness is
undefined when an answer abstains).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.benchmark.corpus_utils import paired_bootstrap

BENCH = Path(__file__).resolve().parent
# (metric, label, skip answers that declined) — mirrors the subsets in answers.py's summary.
METRICS = [
    ("correctness", "Correct vs reference", False),
    ("groundedness", "Claims supported by passages", True),
    ("citation_accuracy", "Cited passage supports the claim", False),
    ("citation_coverage", "Claims with a citation", True),
    ("evidence_recall", "Evidence passages retrieved", False),
]


def _load(name: str) -> dict:
    return json.loads((BENCH / name).read_text(encoding="utf-8"))


def compare() -> dict:
    rag, agent = _load("answers.json"), _load("answers-agent.json")
    if rag.get("pipeline") != agent.get("pipeline"):
        raise SystemExit(f"pipeline mismatch: RAG {rag.get('pipeline')} vs agent {agent.get('pipeline')}; re-run both")
    a_by = {r["id"]: r for r in agent["per_question"]}
    rows = [(r, a_by[r["id"]]) for r in rag["per_question"] if r["id"] in a_by]

    def pairs(metric: str, subset=None, skip_declined: bool = False):
        out = []
        for r, a in rows:
            if subset and not subset(r):
                continue
            if skip_declined and (r["abstained"] or a["abstained"]):
                continue
            if r.get(metric) is None or a.get(metric) is None:
                continue
            out.append((r["id"], float(r[metric]), float(a[metric])))
        return out

    metrics = []
    for key, label, skip in METRICS:
        p = pairs(key, skip_declined=skip)
        if not p:
            continue
        ci = paired_bootstrap([x[2] for x in p], [x[1] for x in p])
        metrics.append({
            "metric": key, "label": label, "n": len(p),
            "rag": round(sum(x[1] for x in p) / len(p), 4), "agent": round(sum(x[2] for x in p) / len(p), 4),
            "delta": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "significant": ci["significant"],
        })

    by_type = []
    for t in sorted({r["type"] for r, _ in rows}):
        p = pairs("correctness", lambda r, t=t: r["type"] == t)
        if p:
            ci = paired_bootstrap([x[2] for x in p], [x[1] for x in p])
            by_type.append({"type": t, "n": len(p), "rag": round(sum(x[1] for x in p) / len(p), 4),
                            "agent": round(sum(x[2] for x in p) / len(p), 4),
                            "delta": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "significant": ci["significant"]})

    flips = [{"id": i, "rag": rv, "agent": av} for i, rv, av in pairs("correctness") if rv != av]
    abst = [(r, a) for r, a in rows if not r["answerable"]]
    return {
        "pipeline": rag["pipeline"],
        "judge": sorted(set(rag.get("judge_models", [])) | set(agent.get("judge_models", []))),
        "n_questions": len(rows),
        "metrics": metrics,
        "by_type": by_type,
        "correctness_changes": {
            "agent_better": [f["id"] for f in flips if f["agent"] > f["rag"]],
            "agent_worse": [f["id"] for f in flips if f["agent"] < f["rag"]],
        },
        "unanswerable": {"n": len(abst), "rag_abstained": sum(r["abstained"] for r, _ in abst),
                         "agent_abstained": sum(a["abstained"] for _, a in abst)},
        "false_abstentions": {"rag": rag["summary"].get("false_abstention_rate"), "agent": agent["summary"].get("false_abstention_rate")},
    }


def to_markdown(c: dict) -> str:
    def pct(v):
        return f"{100 * v:.0f}%"

    def pts(v):
        return f"{100 * v:+.0f}"

    lines = [
        "## Agent vs single-pass RAG",
        "",
        f"Same {c['n_questions']} questions, same indexes, same judge ({', '.join(c['judge'])}); paired bootstrap 95% CIs "
        "on the per-question difference (agent − RAG).",
        "",
        "| Metric | RAG | Agent | Δ (pts) | 95% CI | |",
        "|---|---|---|---|---|---|",
    ]
    for m in c["metrics"]:
        lines.append(f"| {m['label']} (n={m['n']}) | {pct(m['rag'])} | {pct(m['agent'])} | {pts(m['delta'])} | "
                     f"{pts(m['lo'])} to {pts(m['hi'])} | {'significant' if m['significant'] else 'not significant'} |")
    lines += ["", "Correctness by question type (small groups: read the CIs):", "",
              "| Type | n | RAG | Agent | Δ (pts) | 95% CI |", "|---|---|---|---|---|---|"]
    lines += [f"| {t['type']} | {t['n']} | {pct(t['rag'])} | {pct(t['agent'])} | {pts(t['delta'])} | {pts(t['lo'])} to {pts(t['hi'])} |"
              for t in c["by_type"]]
    ch, un = c["correctness_changes"], c["unanswerable"]
    lines += [
        "",
        f"- Correctness changed on {len(ch['agent_better']) + len(ch['agent_worse'])} questions: agent better on "
        f"{', '.join(ch['agent_better']) or 'none'}; worse on {', '.join(ch['agent_worse']) or 'none'}.",
        f"- Unanswerable questions declined: RAG {un['rag_abstained']}/{un['n']}, agent {un['agent_abstained']}/{un['n']}.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    c = compare()
    md = to_markdown(c)
    print(md)
    if args.write:
        (BENCH / "answers-compare.json").write_text(json.dumps(c, indent=1), encoding="utf-8")
        path = BENCH / "ANSWERS.md"
        text = path.read_text(encoding="utf-8").split("\n## Agent vs single-pass RAG")[0].rstrip() + "\n\n"
        path.write_text(text + md, encoding="utf-8")
        print("wrote answers-compare.json and ANSWERS.md")


if __name__ == "__main__":
    main()
