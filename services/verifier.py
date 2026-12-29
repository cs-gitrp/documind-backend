"""
M2 claim verifier (PRD M2, TRD §7): does this passage support this claim? A small NLI cross-encoder
(DeBERTa-v3-xsmall, fine-tuned on (claim, passage) pairs labelled by the LLM verifier) on ONNX Runtime.

Used first by the agent's self-check and by structured generation (services/structured.py); claims it doesn't
confidently support go to the LLM verifier, which alone decides that something is unsupported. Every "yes"/"partial" carries a verbatim evidence sentence from the passage, which
services/claim_check.verify_claims checks exactly like an LLM's quote.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from services import features
from services.language import REFUSALS

logger = logging.getLogger(__name__)
features.register("fast_verifier", default=True)

MODEL_REPO = os.getenv("VERIFIER_MODEL_REPO", "cs-hug/documind-verifier")
MODEL_REVISION = os.getenv("VERIFIER_MODEL_REVISION", "main")
# From this confidence a "yes" is trusted without asking the LLM, for a model whose verifier.json doesn't say (`yes_at`,
# set by training/m2_verifier/train.py: the lowest at which it is right >= 95% of the time on documents it never saw).
CONFIDENCE = 0.96

_SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")
_CITE = re.compile(r"\[(\d{1,2})\]|【(\d{1,2})(?:†[^】]*)?】")
# "The document does not mention X" / "X isn't stated in the passages": statements about the document's
# silence, not factual claims (the LLM check calls them "n/a" too). Both parts, in either order.
_NOT_SAID = re.compile(r"\b(does not|doesn't|do not|don't|is not|isn't|are not|aren't|no (information|mention|details?))\b"
                       r"|\bnot (stated|mentioned|specified|covered|provided|given)\b", re.I)
# "I cannot find this information in the provided document.": the app's own refusal is no claim either. The whole sentence
# has to say so: with a comma or a number in it there may be a fact behind the refusal, and that is still checked.
_REFUSAL = re.compile(r"I (cannot|can't|could not|couldn't) find (this|that|the|any) information\b[^,;:\d]*", re.I)
_DOC_WORD = re.compile(r"\b(document|passage|text|report|source|context)s?\b", re.I)


@dataclass
class Verdict:
    label: str           # yes | partial | no
    confidence: float
    evidence: str        # the passage sentence that best supports the claim ("" for no)


class Verifier:
    def __init__(self, path: Path) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        from services.cpu import cpu_budget

        cfg = json.loads((path / "verifier.json").read_text(encoding="utf-8"))
        self.labels: list[str] = cfg["labels"]
        self.max_len = int(cfg.get("max_len", 384))
        self.yes_at = float(os.getenv("VERIFIER_CONFIDENCE") or cfg.get("yes_at") or CONFIDENCE)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.max_len, strategy="only_first")
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]") or 0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("VERIFIER_THREADS") or min(4, cpu_budget()))
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(str(path / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}     # unused inputs are pruned from the graph

    def probs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """(passage, claim) pairs -> (n, labels) probabilities."""
        enc = self.tokenizer.encode_batch(pairs)
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        logits = self.session.run(None, feed)[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def judge(self, claim: str, passages: list[str]) -> Verdict:
        """The best verdict over the passages the claim cites (a claim needs only one passage to back it)."""
        if not passages:
            return Verdict("no", 1.0, "")
        p = self.probs([(" ".join(text.split()), claim) for text in passages])        # one line, as in training
        yes, partial = self.labels.index("yes"), self.labels.index("partial")
        best = int(np.argmax(p[:, yes] + 0.5 * p[:, partial]))
        i = int(p[best].argmax())
        label = self.labels[i]
        evidence = best_sentence(claim, passages[best]) if label in ("yes", "partial") else ""
        return Verdict(label, float(p[best, i]), evidence)


def best_sentence(claim: str, passage: str) -> str:
    """The passage sentence sharing the most words with the claim: a verbatim quote for the UI."""
    words = set(re.findall(r"\w+", claim.lower()))
    sentences = [s.strip() for s in _SENTENCES.split(passage) if len(s.split()) >= 4]
    if not sentences:
        return passage[:300]
    return max(sentences, key=lambda s: len(words & set(re.findall(r"\w+", s.lower()))))[:400]


def split_claims(answer: str) -> list[dict]:
    """Sentence-level claims with the passages they cite ([n] / 【n】), like the LLM check produces."""
    out = []
    for raw in _SENTENCES.split(answer.replace("**", "")):
        s = re.sub(r"^[\s>*#\-•\d.)]+", "", raw).strip()
        cited = sorted({int(a or b) for a, b in _CITE.findall(s)})
        text = re.sub(r"\s+([.,;:!?])", r"\1", _CITE.sub("", s)).replace("**", "").strip()
        if len(text.split()) < 4 or (not cited and text.endswith(":")):     # "Based on the document:"
            continue
        refusal = _REFUSAL.fullmatch(text) or text.rstrip("।.").lower() in REFUSALS
        negative = refusal or (_NOT_SAID.search(text) and _DOC_WORD.search(text))
        out.append({"text": text, "cited": cited, "negative": bool(negative)})
    return out


_model: Verifier | None = None
_failed = False
_lock = threading.Lock()


def get_model() -> Verifier | None:
    global _model, _failed
    if os.getenv("VERIFIER_MODEL", "1") == "0" or not features.enabled("fast_verifier"):
        return None
    with _lock:
        if _model is None and not _failed:
            try:
                local = os.getenv("VERIFIER_MODEL_DIR")
                if local:
                    path = Path(local)
                else:
                    from huggingface_hub import snapshot_download

                    path = Path(snapshot_download(MODEL_REPO, revision=MODEL_REVISION,
                                                  allow_patterns=["model.onnx", "tokenizer.json", "verifier.json"]))
                _model = Verifier(path)
            except Exception as e:  # noqa: BLE001  (no model: the LLM verifier does all the work, as before)
                logger.warning("verifier model unavailable, using the LLM verifier: %s", e)
                _failed = True
    return _model


def verify_items(items: list[tuple[str, list[int]]], passages: list[str]) -> list[Verdict | None]:
    """
    One verdict per (claim, cited passage numbers), or None where the caller should ask the LLM: the model isn't
    confident, or doesn't say "yes". Only its "yes" is dependable (wrong on 2 of 369 random pairs, 11 Dec 2026): it
    confidently rejected 38 of 369 sentences copied word for word from their passage, and the app deletes what is
    rejected. All None when the model isn't available.
    """
    model = get_model()
    if model is None:
        return [None] * len(items)
    out: list[Verdict | None] = []
    for claim, cites in items:
        ctx = [passages[c - 1] for c in cites if 1 <= c <= len(passages)] or passages
        v = model.judge(claim, ctx)
        out.append(v if v.label == "yes" and v.confidence >= model.yes_at else None)
    return out
