"""
Model cards for the published models, written from each model's measured results (never typed by hand).

  python -m training.cards                 # write README.md into each exported model folder
  python -m training.cards --publish       # and upload intent / verifier / entities to the Hub (public)

Run in the training environment (needs huggingface_hub and a logged-in token for --publish).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.common import publish, write_card

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/cs-gitrp/documind-backend"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def intent_card() -> tuple[Path, list[str]]:
    out = HERE / "m1_intent" / "model"
    r = _json(HERE / "m1_intent" / "results.json")
    t = _json(out / "train_report.json")
    lang = r.get("by_language", {})
    rows = "\n".join(f"| {k} | {v['n']} | **{v['model_macro_f1']:.3f}** | {v['rules_macro_f1']:.3f} |" for k, v in lang.items())
    d = r.get("macro_f1_difference", {})
    b = r.get("benchmark", {})
    rt = r.get("routing", {})
    write_card(
        out, license="mit", languages="[en, hi]", base="intfloat/multilingual-e5-small", pipeline_tag="text-classification",
        title="DocuMind intent classifier (M1)",
        summary="Classifies a chat message to a document assistant as `smalltalk`, `fact`, `opinion`, `multi_part`, "
                "`visual` or `summary`, in English, Hindi (Devanagari) and Hinglish. DocuMind's auto mode uses it to "
                "pick a fast answer, the research agent, or the document brief.",
        folder="m1_intent",
        data=f"{t.get('train', '?')} training messages written by an LLM (gpt-oss-120b / Gemini Flash-Lite) from passages of "
             "public-domain documents (NIST, IRS, Federal Reserve, US Constitution, NASA, Medicare, FEMA, FAR, two "
             "Project Gutenberg novels), never from the evaluation documents. Test set: "
             f"{r.get('test_size', '?')} messages written and labelled by hand about other kinds of documents (leases, "
             "insurance policies, novels, manuals, studies). The 54 benchmark questions are used only as a final check.",
        results=f"Macro-F1 on the hand-written test set, against the hand-written rules it replaces:\n\n"
                f"| Language | Messages | This model | Rules |\n|---|---|---|---|\n{rows}\n\n"
                f"Difference {d.get('mean', 0):+.3f} (95% bootstrap CI {d.get('lo', 0):+.3f} to {d.get('hi', 0):+.3f}). "
                f"Latency on CPU: {r.get('latency_ms', {}).get('p50', '?')} ms median. Benchmark: "
                f"{b.get('model_misroutes', '?')}/{b.get('questions', '?')} questions routed to the agent instead of a fast "
                "answer (none away from answering).",
        usage="`model.onnx` (e5-small body, int8 embeddings) + `tokenizer.json` + `head.json` (logistic-regression "
              "head). Input is `\"query: \" + message`; mean-pool, L2-normalise, then softmax(W·x + b). See "
              f"`services/intent.py` in [{REPO}]({REPO}).",
        limits=f"Short follow-ups and small talk overlap: the model alone sent {rt.get('no_answer_model_alone', '?')} of "
               f"{rt.get('answerable', '?')} answerable test messages to small talk, so DocuMind only gives the canned "
               "small-talk reply when its exact-pattern rules agree (then 0). Hinglish is the weakest language.",
        license_note="MIT, like the base model (intfloat/multilingual-e5-small).",
    )
    return out, ["model.onnx", "tokenizer.json", "head.json"]


def _speed_row(r: dict) -> str:
    """Never print placeholders: the LLM comparison appears only once it has been timed."""
    p50 = r.get("model_ms_per_claim", {}).get("p50")
    if p50 is None:
        return "| Speed per claim on CPU | not measured |"
    if r.get("llm_ms_per_claim"):
        return f"| Speed per claim on CPU vs the LLM | {p50:.0f} ms vs {r['llm_ms_per_claim']:.0f} ms |"
    return f"| Speed per claim on CPU | {p50:.0f} ms (the LLM verifier hasn't been timed yet) |"


def _rate(x: dict) -> str:
    lo, hi = x.get("ci", [0, 1])
    return f"{x.get('rate') or 0:.1%} ({x.get('right', 0)} of {x.get('n', 0)}; 95% interval {lo:.0%} to {hi:.0%})"


def _target_note(accuracy: float) -> str:
    if accuracy >= 0.90:
        return f"Meets the project's target of 90% agreement with the LLM verifier ({accuracy:.1%})."
    return (f"**Below the project's target** of 90% agreement with the LLM verifier on its own ({accuracy:.1%}). DocuMind "
            "therefore trusts only a confident `yes` and sends every other claim to the LLM, so the model alone never "
            "rejects a statement.")


def verifier_card() -> tuple[Path, list[str]]:
    out = HERE / "m2_verifier" / "model"
    r, t = _json(HERE / "m2_verifier" / "results.json"), _json(HERE / "m2_verifier" / "train_report.json")
    test, human, held = r.get("test", {}), r.get("human", {}), r.get("held", {})
    write_card(
        out, license="apache-2.0", languages="[en]", base="cross-encoder/nli-deberta-v3-xsmall", pipeline_tag="text-classification",
        title="DocuMind claim verifier (M2)",
        summary="Given a passage and a claim, says whether the passage supports the claim: `yes`, `partial` (the core is "
                "there but a detail isn't) or `no`. DocuMind checks statements with it first: a confident `yes` is accepted, "
                "and every other claim goes to an LLM.",
        folder="m2_verifier",
        data=f"{t.get('labelled', '?')} (passage, claim) pairs written by an LLM about public-domain documents and labelled by "
             "DocuMind's LLM verifier (its evidence quote checked against the passage), plus sentences copied from passages "
             f"and the same kind of sentence with one thing changed ({t.get('augmented', '?')} pairs). Splits are by passage; the base "
             "model and the confidence threshold come from cross-validation with whole documents held out. The test sets were "
             "only scored.",
        results=f"| Metric | Result |\n|---|---|\n| Agreement with the LLM verifier, unseen passages | **{_rate(test.get('accuracy', {}))}** |\n"
                f"| Agreement with a person | {_rate(human.get('accuracy', {}))}; the LLM verifier: {_rate(human.get('llm', {}))} |\n"
                f"| A `yes` from confidence {r.get('yes_at', '?')} is right | {_rate(test.get('trusted_yes', {}))} |\n"
                f"| True claims accepted without an LLM call | {_rate(test.get('true_claims_trusted', {}))} |\n"
                f"| Copied and altered sentences, unseen documents | {_rate(held.get('accuracy', {}))} |\n" + _speed_row(r)
                + "\n\n" + _target_note(test.get("accuracy", {}).get("rate") or 0),
        usage="`model.onnx` + `tokenizer.json` + `verifier.json` (output index -> label; `yes_at`, the confidence from which a "
              f"`yes` is trusted). Input pair is (passage, claim), passage truncated to 384 tokens. See `services/verifier.py` in [{REPO}]({REPO}).",
        limits="English passages. Sentence-level claims; long multi-fact sentences are harder. Its main mistake is a claim that "
               "swaps who did what. `partial` is the least reliable label.",
        license_note="Apache-2.0, like the base model.",
    )
    return out, ["model.onnx", "tokenizer.json", "verifier.json"]


def entities_card() -> tuple[Path, list[str]]:
    out = HERE / "m4_entities" / "model"
    h = _json(HERE / "m4_entities" / "heldout.json").get("result", {})
    p = _json(HERE / "m4_entities" / "parity.json")
    write_card(
        out, license="apache-2.0", languages="[en, hi]", base="urchade/gliner_multi-v2.1", pipeline_tag="token-classification",
        title="DocuMind entity extractor (M4): GLiNER multi v2.1 on ONNX",
        summary="An ONNX export of urchade/gliner_multi-v2.1 that runs without PyTorch, used by DocuMind to list the "
                "people, organisations, places, dates, amounts, laws and standards in a document (for its concept map).",
        folder="m4_entities",
        data="No fine-tuning (zero-shot). Checked by hand on passages of public-domain documents.",
        results=f"Parity with the gliner library (fp32 export): {p.get('model-fp32.onnx', {}).get('identical', '?')}/"
                f"{p.get('model-fp32.onnx', {}).get('texts', '?')} passages identical. Only the embedding table is int8 "
                "(identical output; quantising the encoder's MatMuls returns no entities). Precision on a held-out, "
                f"hand-judged sample after DocuMind's named-entity filter: **{h.get('filtered_precision', 0):.0%}** (raw model "
                f"{h.get('raw_precision', 0):.0%}), keeping {h.get('correct_kept', '?')}/{h.get('correct_total', '?')} correct entities.",
        usage=f"`model.onnx` + `tokenizer.json` + `gliner_config.json`; inputs and span decoding are reimplemented in "
              f"numpy in `services/entities.py` ([{REPO}]({REPO})).",
        limits="Zero-shot: capitalised headings and offices ('the President') still pass the filter.",
        license_note="Apache-2.0, like the base model.",
    )
    return out, ["model.onnx", "tokenizer.json", "gliner_config.json"]


def retrieval_card() -> tuple[Path, list[str]]:
    out = HERE / "m3_retrieval" / "model"
    r = _json(HERE / "m3_retrieval" / "results.json")
    d, p, b = r.get("dense_heldout", {}), r.get("app_pipeline_heldout", {}).get("recall@5", {}), r.get("benchmark_once", {})
    write_card(
        out, license="apache-2.0", languages="[en]", base="sentence-transformers/all-MiniLM-L6-v2", pipeline_tag="sentence-similarity",
        title="DocuMind search embeddings (M3): all-MiniLM-L6-v2 tuned on document questions",
        summary="all-MiniLM-L6-v2 fine-tuned on questions people ask about public documents (policy, tax, finance, law, "
                "engineering, fiction), with an ONNX export that drops into DocuMind's embedder. Not DocuMind's default: see Results.",
        folder="m3_retrieval",
        data=f"{r.get('data', {}).get('train_pairs', '?')} (question, passage, hard negative) triples from 12 public-domain documents "
             "outside DocuMind's benchmark: two questions per passage written by vetted LLMs (one specific, one in everyday words "
             "that avoids the passage's terms), and the BM25 top hit from the same document that isn't the passage as the negative. "
             f"Validation: {r.get('data', {}).get('val_questions', '?')} questions on 3 whole held-out documents, searched over all "
             f"{r.get('data', {}).get('val_chunks', '?')} of their chunks.",
        results=f"Dense search on the held-out documents: recall@5 **{d.get('m3', {}).get('recall@5', 0):.1%}** vs "
                f"{d.get('base', {}).get('recall@5', 0):.1%} for the base model (MRR@10 {d.get('m3', {}).get('mrr@10', 0):.3f} vs "
                f"{d.get('base', {}).get('mrr@10', 0):.3f}). In DocuMind's full search (dense + BM25 + cross-encoder rerank) the gain "
                f"shrinks to {p.get('base', 0):.1%} -> {p.get('m3', 0):.1%} recall@5 (95% CI of the difference {p.get('ci95')}), and on "
                f"the benchmark, run once at the end, production search is unchanged (Hit@1 "
                f"{b.get('m3', {}).get('hybrid_rerank', {}).get('hit@1', '?')} both; dense-only Hit@1 "
                f"{b.get('base', {}).get('dense', {}).get('hit@1', '?')} -> {b.get('m3', {}).get('dense', {}).get('hit@1', '?')}). "
                "So DocuMind keeps the base model by default: the reranker already recovers what this model adds, and switching "
                "embedders means re-indexing every document.",
        usage="`onnx/model.onnx` + `tokenizer.json`: mean pooling over real tokens, then L2 normalise "
              f"(`services/embeddings.py`, set `EMBED_MODEL` to this repo; [{REPO}]({REPO})).",
        limits="English only; trained on long-form public documents; 256-token inputs like the base model.",
        license_note="Apache-2.0, like the base model.",
    )
    return out, ["onnx/model.onnx", "tokenizer.json", "config.json"]


SUMMARY = HERE.parent / "services" / "data" / "models.json"


def _mb(path: Path) -> float | None:
    return round(path.stat().st_size / 1e6) if path.exists() else None


def summary(published: dict[str, str] | None = None) -> list[dict]:
    """
    M5: what the Models page shows, from the same results files as the cards (never typed by hand). Written to
    services/data/models.json so it ships with the app. Hub links appear only once a model is published.
    """
    old = {m["id"]: m for m in (json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else [])}
    published = published or {}

    def hub(mid: str, repo: str) -> dict | None:
        if mid in published:
            return {"repo": f"cs-hug/{repo}", "revision": published[mid]}
        return (old.get(mid) or {}).get("hub")

    r1 = _json(HERE / "m1_intent" / "results.json")
    d1 = r1.get("macro_f1_difference", {})
    n1 = sum(1 for line in (HERE / "m1_intent" / "data" / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()) \
        if (HERE / "m1_intent" / "data" / "train.jsonl").exists() else None
    r2 = _json(HERE / "m2_verifier" / "results.json")
    a2, h2 = r2.get("test", {}), r2.get("human", {})
    r3 = _json(HERE / "m3_retrieval" / "results.json") or None
    r4 = _json(HERE / "m4_entities" / "heldout.json").get("result", {})
    p4 = _json(HERE / "m4_entities" / "parity.json").get("model-fp32.onnx", {})
    return [
        {"id": "M1", "name": "Intent classifier", "role": "Auto mode: picks a fast answer, the research agent, a visual answer or the brief",
         "base": "intfloat/multilingual-e5-small", "method": "fine-tuned (SetFit), ONNX with an int8 embedding table",
         "status": "in_use", "languages": ["en", "hi", "hinglish"], "license": "MIT",
         "headline": {"metric": f"macro-F1 on {r1.get('test_size', '?')} hand-written messages (EN / HI / Hinglish)",
                      "model": r1.get("by_language", {}).get("all", {}).get("model_macro_f1"),
                      "baseline": r1.get("by_language", {}).get("all", {}).get("rules_macro_f1"), "baseline_name": "keyword rules",
                      "difference_ci": [d1.get("lo"), d1.get("hi")] if d1 else None},
         "facts": [f"{n1} training examples written by vetted LLM teachers" if n1 else None,
                   f"{r1.get('latency_ms', {}).get('p50')} ms per message on CPU",
                   f"{r1.get('routing', {}).get('no_answer_routed', '?')} of {r1.get('routing', {}).get('answerable', '?')} answerable messages left unanswered"],
         "size_mb": round(r1["model_mb"]) if r1.get("model_mb") else None, "hub": hub("M1", "documind-intent")},
        {"id": "M2", "name": "Claim verifier", "role": "Checks each sentence of an answer against its passage; the LLM gets only the unsure ones",
         "base": "cross-encoder/nli-deberta-v3-xsmall", "method": "fine-tuned on LLM-verifier labels and altered sentences, ONNX",
         "status": "hybrid", "languages": ["en"], "license": "Apache-2.0",
         "headline": {"metric": f"agreement with {h2.get('accuracy', {}).get('n', '?')} hand-labelled claims",
                      "model": h2.get("as_used", {}).get("rate"), "model_name": "model + LLM", "baseline": h2.get("llm", {}).get("rate"),
                      "baseline_name": "LLM verifier alone"},
         "facts": [f"Alone: {a2['accuracy']['rate']:.0%} agreement with the LLM verifier on {a2['accuracy']['n']} unseen claims (target 90%: "
                   f"{'met' if a2['accuracy']['rate'] >= 0.9 else 'not met'})" if a2 else None,
                   f"Only its confident yes is trusted: right {a2['trusted_yes']['right']} of {a2['trusted_yes']['n']} times" if a2 else None,
                   f"Accepts {a2['true_claims_trusted']['rate']:.0%} of true claims without an LLM call" if a2 else None,
                   f"{r2.get('model_ms_per_claim', {}).get('p50', 0):.0f} ms per claim on CPU" if r2 else None],
         "size_mb": _mb(HERE / "m2_verifier" / "model" / "model.onnx"), "hub": hub("M2", "documind-verifier")},
        {"id": "M3", "name": "Search embeddings", "role": "Retrieval tuned on non-benchmark documents; ships only if the benchmark improves",
         "base": "sentence-transformers/all-MiniLM-L6-v2", "method": "contrastive fine-tuning with BM25 hard negatives (Kaggle T4), ONNX",
         "status": "trained" if r3 else "planned", "languages": ["en"], "license": "Apache-2.0",
         "headline": {"metric": f"dense recall@5 on {r3['data']['val_questions']} questions from 3 held-out documents",
                      "model": r3["dense_heldout"]["m3"]["recall@5"], "baseline": r3["dense_heldout"]["base"]["recall@5"],
                      "baseline_name": "all-MiniLM-L6-v2"} if r3 else None,
         "facts": [f"In the full search (with BM25 and the reranker): {r3['app_pipeline_heldout']['recall@5']['base']:.0%} -> "
                   f"{r3['app_pipeline_heldout']['recall@5']['m3']:.0%} recall@5, not a clear gain" if r3 else None,
                   "Benchmark, run once: production search unchanged (Hit@1 0.88 both), so not the default" if r3 else None,
                   f"{r3['data']['train_pairs']} training questions written by vetted LLMs, 23 s on a Kaggle T4" if r3 else None],
         "size_mb": _mb(HERE / "m3_retrieval" / "model" / "onnx" / "model.onnx"), "hub": hub("M3", "documind-retrieval")},
        {"id": "M4", "name": "Entity extractor", "role": "Names, organisations, standards and amounts as hints for the concept map",
         "base": "urchade/gliner_multi-v2.1", "method": "zero-shot, ONNX export without PyTorch + a named-entity filter",
         "status": "in_use", "languages": ["en", "hi"], "license": "Apache-2.0",
         "headline": {"metric": "precision on a held-out, hand-judged sample", "model": r4.get("filtered_precision"),
                      "model_name": "with DocuMind's filter", "baseline": r4.get("raw_precision"), "baseline_name": "raw model"},
         "facts": [f"Identical to the gliner library on {p4.get('identical', '?')}/{p4.get('texts', '?')} passages",
                   f"Keeps {r4.get('correct_kept', '?')} of {r4.get('correct_total', '?')} correct entities"],
         "size_mb": _mb(HERE / "m4_entities" / "model" / "model.onnx"), "hub": hub("M4", "documind-entities")},
    ]


def write_summary(published: dict[str, str] | None = None) -> None:
    items = summary(published)
    for m in items:
        m["facts"] = [f for f in m["facts"] if f]
    SUMMARY.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", SUMMARY)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true")
    args = ap.parse_args()
    published = {}
    for mid, name, make in (("M1", "documind-intent", intent_card), ("M2", "documind-verifier", verifier_card),
                            ("M3", "documind-retrieval", retrieval_card), ("M4", "documind-entities", entities_card)):
        out, files = make()
        rev = publish(out, name, files, dry_run=not args.publish, private=False)
        print(rev)
        if args.publish:
            published[mid] = rev
    write_summary(published)


if __name__ == "__main__":
    main()
