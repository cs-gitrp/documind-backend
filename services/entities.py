"""
M4 entity extraction (PRD M4, TRD §7): people, organisations, products, dates, amounts and more, per passage.

GLiNER (urchade/gliner_multi-v2.1, Apache-2.0, zero-shot: the entity types are given as text) exported to
ONNX by training/m4_entities/export.py, run here with onnxruntime + tokenizers, no torch. The input
preparation and span decoding reproduce the gliner library exactly (training/m4_entities/parity.py checks
it against GLiNER.predict_entities). Feeds the concept map (S3) and actions (D1).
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

logger = logging.getLogger(__name__)

MODEL_REPO = os.getenv("ENTITY_MODEL_REPO", "cs-hug/documind-entities")
MODEL_REVISION = os.getenv("ENTITY_MODEL_REVISION", "main")
LABELS = ("person", "organization", "product", "location", "date", "money", "percentage", "law or regulation",
          "standard or framework", "event")
THRESHOLD = 0.5

_WORDS = re.compile(r"\w+(?:[-_]\w+)*|\S")

# Zero-shot GLiNER also tags generic nouns ("individuals", "you", "the child", "Banks" at a sentence
# start). Names must carry a proper noun or an acronym; numbers must carry a digit.
_NAMED = {"person", "organization", "product", "location", "law or regulation", "standard or framework", "event"}
_NUMERIC = {"money", "percentage"}
_DETERMINERS = re.compile(r"^(the|a|an|this|that|these|those|its|their|our|your|his|her|my)\s+", re.I)
_PRONOUNS = {"i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them", "someone", "anyone", "everyone"}
_MONTHS = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\b", re.I)


def is_specific(span: str, label: str, passage: str) -> bool:
    """True for a named entity / a concrete value; False for generic nouns the model picked up."""
    s = _DETERMINERS.sub("", span.strip())
    if not s or s.lower() in _PRONOUNS:
        return False
    if label in _NUMERIC:
        return bool(re.search(r"\d", s))
    if label == "date":
        return bool(re.search(r"\d", s) or _MONTHS.search(s))
    if label not in _NAMED:
        return True
    words = re.findall(r"[^\W\d_][\w'.&-]*", s)
    if any(len(w) >= 2 and w.isupper() for w in words):            # NASA, IRS, AIG
        return True
    caps = [w for w in words if w[0].isupper()]
    if not caps:
        return False
    # One capitalised word that also appears in lowercase in the passage is a common noun at a
    # sentence start or in a heading ("Banks", "Organizations", "District").
    if len(words) == 1 and re.search(rf"\b{re.escape(words[0].lower())}\b", passage):
        return False
    # Every capitalised word is just a sentence/heading-initial common word ("Organizations", "The child").
    return not all(re.search(rf"\b{re.escape(w.lower())}\b", passage) for w in caps) or len(caps) >= 2


@dataclass
class Entity:
    text: str
    label: str
    score: float
    start: int      # character offsets in the input text
    end: int


class EntityModel:
    def __init__(self, path: Path) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        from services.cpu import cpu_budget

        cfg = json.loads((path / "gliner_config.json").read_text(encoding="utf-8"))
        self.max_width, self.max_len = int(cfg["max_width"]), int(cfg["max_len"])
        self.ent, self.sep = cfg["ent_token"], cfg["sep_token"]
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("ENTITY_THREADS") or min(8, cpu_budget()))
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(str(path / "model.onnx"), opts, providers=["CPUExecutionProvider"])

    def _inputs(self, words: list[str], labels: list[str]) -> dict[str, np.ndarray]:
        prompt: list[str] = []
        for label in labels:
            prompt += [self.ent, label]
        prompt.append(self.sep)
        enc = self.tokenizer.encode(prompt + words, is_pretokenized=True)
        word_ids = enc.word_ids
        skip = len(prompt)
        mask, prev = [], None
        for wid in word_ids:
            if wid is None or wid < skip or wid == prev:
                mask.append(0)
            else:
                mask.append(wid - skip + 1)
            prev = wid
        n = len(words)
        starts = np.repeat(np.arange(n), self.max_width)
        ends = starts + np.tile(np.arange(self.max_width), n)
        return {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            "words_mask": np.array([mask], dtype=np.int64),
            "text_lengths": np.array([[n]], dtype=np.int64),
            "span_idx": np.stack([starts, ends], axis=1)[None].astype(np.int64),
            "span_mask": (ends <= n - 1)[None],
        }

    def extract(self, text: str, labels: list[str] | tuple[str, ...] = LABELS, threshold: float = THRESHOLD,
                specific_only: bool = True) -> list[Entity]:
        """Entities in reading order. `specific_only=False` returns the raw model output (parity checks)."""
        found = self._extract(text, labels, threshold)
        return [e for e in found if is_specific(e.text, e.label, text)] if specific_only else found

    def _extract(self, text: str, labels: list[str] | tuple[str, ...], threshold: float) -> list[Entity]:
        matches = list(_WORDS.finditer(text))[: self.max_len]
        if not matches:
            return []
        words = [m.group(0) for m in matches]
        labels = list(labels)
        logits = self.session.run(None, self._inputs(words, labels))[0][0]       # (words, width, labels)
        probs = 1 / (1 + np.exp(-logits))
        n = len(words)
        cands = []
        for s, w, c in zip(*np.nonzero(probs > threshold), strict=True):
            e = s + w
            if e < n:
                cands.append((float(probs[s, w, c]), int(s), int(e), int(c)))
        # Flat NER: highest score first, no overlapping spans.
        cands.sort(key=lambda t: -t[0])
        taken: list[tuple[int, int]] = []
        out = []
        for score, s, e, c in cands:
            if any(not (e < ts or s > te) for ts, te in taken):
                continue
            taken.append((s, e))
            a, b = matches[s].start(), matches[e].end()
            out.append(Entity(text[a:b], labels[c], round(score, 4), a, b))
        return sorted(out, key=lambda x: x.start)


_model: EntityModel | None = None
_failed = False
_lock = threading.Lock()


def get_model() -> EntityModel | None:
    global _model, _failed
    if os.getenv("ENTITY_MODEL", "1") == "0":
        return None
    with _lock:
        if _model is None and not _failed:
            try:
                local = os.getenv("ENTITY_MODEL_DIR")
                if local:
                    path = Path(local)
                else:
                    from huggingface_hub import snapshot_download

                    path = Path(snapshot_download(MODEL_REPO, revision=MODEL_REVISION,
                                                  allow_patterns=["model.onnx", "tokenizer.json", "gliner_config.json"]))
                _model = EntityModel(path)
            except Exception as e:  # noqa: BLE001  (feature degrades, the app keeps working)
                logger.warning("entity model unavailable: %s", e)
                _failed = True
    return _model


# ── The "entities" artifact: every entity in a document, grouped, with its passages ──

features.register("entities", default=True)
VERSION = "1"
MAX_ENTITIES = 300


def build_index(chunks: list[str], pages: list[int], model: EntityModel, report=None) -> dict:
    """Group mentions by (normalised text, type); each group keeps where it occurs (chunk ids and pages)."""
    groups: dict[tuple[str, str], dict] = {}
    for i, chunk in enumerate(chunks):
        for e in model.extract(chunk):
            key = (re.sub(r"\W+", " ", _DETERMINERS.sub("", e.text)).strip().lower(), e.label)
            if not key[0]:
                continue
            g = groups.setdefault(key, {"text": e.text, "label": e.label, "mentions": 0, "chunks": [], "pages": [],
                                        "score": 0.0, "_forms": {}})
            g["mentions"] += 1
            g["score"] = max(g["score"], e.score)
            g["_forms"][e.text] = g["_forms"].get(e.text, 0) + 1
            if i not in g["chunks"]:
                g["chunks"].append(i)
            page = pages[i] if i < len(pages) else None
            if page is not None and page not in g["pages"]:
                g["pages"].append(page)
        if report and (i % 10 == 0 or i == len(chunks) - 1):
            report(f"Reading passage {i + 1} of {len(chunks)}", 5 + 90 * (i + 1) / max(len(chunks), 1))
    out = []
    for g in groups.values():
        g["text"] = max(g.pop("_forms").items(), key=lambda kv: (kv[1], kv[0][:1].isupper()))[0]
        g["score"] = round(g["score"], 3)
        out.append(g)
    out.sort(key=lambda g: (-g["mentions"], -g["score"]))
    by_label: dict[str, int] = {}
    for g in out:
        by_label[g["label"]] = by_label.get(g["label"], 0) + 1
    return {"entities": out[:MAX_ENTITIES], "total": len(out), "by_label": by_label, "labels": list(LABELS),
            "model": f"{MODEL_REPO}@{MODEL_REVISION}"}


def _register() -> None:
    from services import artifacts, jobs

    @artifacts.register("entities", version=VERSION, feature="entities")
    def build_entities(doc, params, report) -> jobs.BuildOutput:
        from config import INDEX_DIR

        model = get_model()
        if model is None:
            raise RuntimeError("The entity model isn't available on this server.")
        meta = json.loads((Path(INDEX_DIR) / f"{doc.id}_meta.json").read_text(encoding="utf-8"))
        payload = build_index(meta.get("chunks") or [], meta.get("pages") or [], model, report)
        return jobs.BuildOutput(payload=payload, models=[f"gliner:{MODEL_REPO}"])


_register()
