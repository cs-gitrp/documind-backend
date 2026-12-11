"""
M1 intent classifier (PRD M1, TRD §7): what kind of message is this?

  smalltalk   greetings, thanks, goodbyes, "ok", "what can you do"        -> fixed reply, no LLM
  fact        anything the document can answer, including what it recommends or calls "most serious"
  opinion     the user wants the assistant's own judgement or recommendation
  multi_part  two or more questions in one, or a comparison                -> agent
  visual      a diagram, chart, flowchart, timeline, table or mind map    -> visual answer (S4)
  summary     an overview of the whole document or a large part of it     -> brief (S1)

`classify()` uses the trained model (multilingual-e5-small fine-tuned with SetFit, ONNX, CPU) when it is
available and falls back to `rules()`, the hand-written baseline the model has to beat. Works on English,
Hindi and Hinglish.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

LABELS = ("smalltalk", "fact", "opinion", "multi_part", "visual", "summary")

# ── Baseline: rules ──────────────────────────────────────────────────────

_VISUAL = re.compile(
    r"\b(diagram|flow ?chart|chart|graph|plot|timeline|mind ?map|concept map|visuali[sz]e|visual|draw|sketch|"
    r"table|tabular|infographic|tree|hierarchy|org chart|map out|डायग्राम|चार्ट|टेबल|तालिका|टाइमलाइन|फ्लोचार्ट)\b",
    re.I,
)
_SUMMARY = re.compile(
    r"\b(summar(y|ise|ize|ies)|overview|tl;?dr|gist|key (points|takeaways|ideas)|main (points|ideas|takeaways)|"
    r"in (a )?nutshell|recap|brief me|what is this (document|doc|pdf|file|report) about|"
    r"सारांश|संक्षेप|मुख्य बातें|saransh|sankshep|summary (do|dijiye|batao|bata do))\b",
    re.I,
)
_MULTI = re.compile(
    r"\b(compare|comparison|contrast|difference(s)? between|differ from|vs\.?|versus|how (do|does) .{3,40} relate|"
    r"both|each of|तुलना|अंतर|फर्क|farak|fark|antar|tulna)\b|\?.+\?|\b(and|also|aur|और) (what|how|why|which|who|when|where|kya|kaise|kyun|क्या|कैसे|क्यों)\b",
    re.I,
)


def rules(text: str) -> str:
    """The pre-M1 behaviour (small talk and opinion regexes) plus keyword rules for the new routes."""
    from services.conversation import smalltalk_kind, wants_reasoning

    if smalltalk_kind(text):
        return "smalltalk"
    if _VISUAL.search(text):
        return "visual"
    if _SUMMARY.search(text):
        return "summary"
    if _MULTI.search(text):
        return "multi_part"
    if wants_reasoning(text):
        return "opinion"
    return "fact"


# Wording that asks for two things: a joiner followed by a second question or order, or a comparison. The model alone
# calls some single questions multi-part ("Which measure deals with evaluation and ensuring the system can fail
# safely?"), which costs the agent's several calls for one answer. 403 of 416 real two-part messages match (11 Dec 2026).
_ASK = (r"(?:what\w*|how|why|which|who\w*|when|where|whether|is|are|was|were|does|do|did|has|have|can|could|should|will|"
        r"would|list|explain|tell|describe|show|give|say|name|state|compare)")
_TWO_EN = re.compile(
    r"\b(?:and|also|or|plus|then|but)\b[\s,]+(?:(?:also|then|if so,?|if not,?|please|in|by|to|for|at|with|on|under|from|of)\s+)?"
    rf"{_ASK}\b|[?;.]\s+(?:and |also,? |or |but )?{_ASK}\b|,\s*{_ASK}\b|\bcompar\w*|\bcontrast|\bdifferences?\b|"
    r"\bdiffer from\b|\bhow (?:do|does|did)\b.*\bdiffer\b|\bvs\.?\b|\bversus\b|\brelat\w+ (?:to|between)\b", re.I | re.S)
_TWO_HI = re.compile(
    r"(?:\b(?:aur|ya|tatha|lekin|phir)\b|और|या|तथा|लेकिन|[,;?।])\s.*(?:\b(?:kya|kaise|kyu[n]?|kab|kahan?|kaun\w*|kitn\w+|kis\w*|"
    r"batao|batado|bataiye|samjhao)\b|क्या|कैसे|क्यों|कब|कहाँ|कहां|कौन|कितन|किस|किन|बता|समझा)|\b(?:tulna|antar|fark|farak|farq)\b|"
    r"\bke beech\b|तुलना|अंतर|फर्क|फ़र्क|बनाम|अलग है", re.I | re.S)


def asks_two_things(text: str) -> bool:
    return bool(_TWO_EN.search(text) or _TWO_HI.search(text))


def settle(label: str, text: str) -> str:
    """The model's label, except that "multi_part" needs wording that asks for two things."""
    return "fact" if label == "multi_part" and not asks_two_things(text) else label


# ── The model ────────────────────────────────────────────────────────────

MODEL_REPO = os.getenv("INTENT_MODEL_REPO", "cs-hug/documind-intent")
MODEL_REVISION = os.getenv("INTENT_MODEL_REVISION", "main")
MAX_TOKENS = 64


@dataclass
class Intent:
    label: str
    confidence: float
    source: str          # "model" or "rules"
    ms: float = 0.0


class IntentModel:
    """e5-small body (ONNX, mean pooling, L2) + logistic-regression head (head.json)."""

    def __init__(self, path: Path) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        from services.cpu import cpu_budget

        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>") or 1, pad_token="<pad>")
        head = json.loads((path / "head.json").read_text(encoding="utf-8"))
        self.labels = head["labels"]
        self.prefix = head.get("prefix", "query: ")
        self.W = np.array(head["coef"], dtype=np.float32)
        self.b = np.array(head["intercept"], dtype=np.float32)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, cpu_budget())
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(str(path / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def probs(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer.encode_batch([self.prefix + t for t in texts])
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self.session.run(None, feed)[0]
        m = mask[..., None].astype(np.float32)
        pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
        logits = pooled @ self.W.T + self.b
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


_model: IntentModel | None = None
_failed = False
_lock = threading.Lock()


def _model_path() -> Path | None:
    local = os.getenv("INTENT_MODEL_DIR")
    if local:
        return Path(local) if (Path(local) / "model.onnx").exists() else None
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_REPO, revision=MODEL_REVISION, allow_patterns=["model.onnx", "tokenizer.json", "head.json"]))


def get_model() -> IntentModel | None:
    """The trained model, or None (not published yet, offline, turned off): callers then use rules()."""
    global _model, _failed
    if os.getenv("INTENT_MODEL", "1") == "0":
        return None
    with _lock:
        if _model is None and not _failed:
            try:
                path = _model_path()
                _model = IntentModel(path) if path else None
                _failed = _model is None
            except Exception as e:  # noqa: BLE001  (no network, repo missing, bad file: the rules still work)
                logger.warning("intent model unavailable, using rules: %s", e)
                _failed = True
    return _model


def classify(text: str) -> Intent:
    t0 = time.perf_counter()
    model = get_model()
    if model is None:
        return Intent(rules(text), 1.0, "rules", round((time.perf_counter() - t0) * 1000, 2))
    p = model.probs([text])[0]
    i = int(p.argmax())
    return Intent(settle(model.labels[i], text), float(p[i]), "model", round((time.perf_counter() - t0) * 1000, 2))
