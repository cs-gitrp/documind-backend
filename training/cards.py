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
    if r.get("llm_ms_per_claim") and r.get("speedup"):
        return f"| Speed per claim on CPU vs the LLM | {p50:.0f} ms vs {r['llm_ms_per_claim']:.0f} ms ({r['speedup']}x faster) |"
    return f"| Speed per claim on CPU | {p50:.0f} ms (the LLM verifier hasn't been timed yet) |"


def _target_note(a: dict) -> str:
    acc = a.get("accuracy", 0)
    if acc >= 0.90:
        return f"Meets the project's target of 90% agreement with the LLM verifier ({acc:.1%})."
    return (f"**Below the project's target** of 90% agreement with the LLM verifier on its own ({acc:.1%}). DocuMind "
            "therefore trusts it only above the confidence threshold and sends every other claim to the LLM.")


def verifier_card() -> tuple[Path, list[str]]:
    out = HERE / "m2_verifier" / "model"
    r = _json(HERE / "m2_verifier" / "results.json")
    a, h = r.get("agreement_test", {}), r.get("human_test", {})
    write_card(
        out, license="apache-2.0", languages="[en]", base="cross-encoder/nli-deberta-v3-xsmall", pipeline_tag="text-classification",
        title="DocuMind claim verifier (M2)",
        summary="Given a passage and a claim, says whether the passage supports the claim: `yes`, `partial` (the core is "
                "there but a detail isn't) or `no`. DocuMind checks answers with it first and asks an LLM only about the "
                "claims it is unsure of.",
        folder="m2_verifier",
        data=f"{r.get('sizes', {}).get('train', '?')} (passage, claim) training pairs. Claims of mixed faithfulness were "
             "written by an LLM about passages of public-domain documents; every pair was labelled by DocuMind's LLM "
             "verifier (its evidence quote checked against the passage). Splits are by passage. "
             f"{h.get('n', '?')} test pairs were also labelled by hand.",
        results=f"| Metric | Result |\n|---|---|\n| Agreement with the LLM verifier (held-out passages) | **{a.get('accuracy', 0):.1%}** "
                f"(supported vs not: {a.get('supported_vs_not', 0):.1%}, kappa {a.get('kappa', 0):.2f}) |\n"
                f"| Claims decided without an LLM call (confidence >= {r.get('threshold', {}).get('value', '?')}) | "
                f"{a.get('confident_share', 0):.0%}, agreeing {a.get('confident_accuracy', 0):.1%} |\n"
                f"| Hand-labelled set: LLM / model / model+LLM | {h.get('llm_vs_human', 0):.1%} / {h.get('model_vs_human', 0):.1%} / "
                f"{h.get('hybrid_vs_human', 0):.1%} |\n" + _speed_row(r) + "\n\n" + _target_note(a),
        usage="`model.onnx` + `tokenizer.json` + `verifier.json` (output index -> label). Input pair is (passage, claim), "
              f"passage truncated to 384 tokens. See `services/verifier.py` in [{REPO}]({REPO}).",
        limits="English passages. Sentence-level claims; long multi-fact sentences are harder. 'partial' is the least "
               "reliable label, which is why low-confidence verdicts go to the LLM.",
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true")
    args = ap.parse_args()
    for name, make in (("documind-intent", intent_card), ("documind-verifier", verifier_card), ("documind-entities", entities_card)):
        out, files = make()
        print(publish(out, name, files, dry_run=not args.publish, private=False))


if __name__ == "__main__":
    main()
