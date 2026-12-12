"""
S6 Audio overview (PRD S6, TRD §6 S6): a short two-voice conversation about the document, with a transcript in
which every line cites its passage.

1. Script: through services/structured.py from passages spread over the whole document. The unit is an
   exchange (the host's question + the guest's cited answer), verified together and kept or dropped
   together, so a dropped claim never leaves a question hanging. The intro and outro are fixed text with no
   facts in them. Nothing is synthesised unless the checker ran (the overview promises its facts are checked).
2. Speech: Kokoro on the CPU (services/speech.py), a line at a time, so each transcript line knows when it plays.
   Not on ZeroGPU: its ~5 min/day is kept for reading scanned tables and charts (U1).
3. Stored as an MP3 artifact file; the payload carries the timed, cited transcript for the player.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from pathlib import Path

from pydantic import BaseModel, Field

from services import artifacts, features, jobs, structured
from services.structured import Cited

logger = logging.getLogger(__name__)
features.register("audio_overview", default=True)

VERSION = "1"
PASSAGES = 24
MIN_EXCHANGES, MAX_EXCHANGES = 4, 12


class Exchange(Cited):
    question: str = Field(description="the host's line: a short, natural question or lead-in to the next point; "
                                      "it adds no facts of its own")
    answer: str = Field(description="the guest's answer: three or four spoken sentences, every fact from the cited "
                                    "passages; no lists, no markdown, no page numbers")

    def claim(self) -> str:
        return f"{self.question} {self.answer}"


class Script(BaseModel):
    exchanges: list[Exchange] = Field(description=f"{MIN_EXCHANGES + 6} to {MAX_EXCHANGES} exchanges that walk "
                                                  "through the document's main points in a sensible order")


TASK = """Write a short audio conversation about this document between a curious host and a guest who knows it.
It will be read aloud by two voices, so write for the ear: short sentences, plain words, no lists or symbols.
- Walk through the main points in order: what the document is, its key facts and numbers, and what follows.
- Each exchange: the host asks or leads in; the guest answers from the passages and cites them.
- The host never states facts; the guest states only what the cited passages say.
- Length matters: 3 to 4 minutes spoken, so 450 to 650 words in total. That is 10 to 12 exchanges with answers of
  three or four sentences; a shorter script is too short. (Measured 8 Dec 2026: "aim for 450-650 words" gave ~350.)
Use only what the passages state."""

_SPACE = re.compile(r"\s+")


def _clean(text: str) -> str:
    """Spoken text: no markdown or citation marks the voice would read out."""
    text = re.sub(r"[*_`#>]|\[\d+\]|【\d+】", "", text or "")
    return re.sub(r"\s+([.,;:!?])", r"\1", _SPACE.sub(" ", text)).strip()


def _title(filename: str) -> str:
    stem = Path(filename or "this document").stem.replace("_", " ").replace("-", " ")
    return _SPACE.sub(" ", stem).strip() or "this document"


def build(doc, report: jobs.Report) -> jobs.BuildOutput:
    import config
    from services import speech
    from services.brief import _spread, load_chunks

    chunks = load_chunks(doc.id, config.INDEX_DIR)
    if not chunks:
        raise jobs.UserFacingError("This document has no text to talk about.")
    passages = _spread(chunks, PASSAGES)
    report("Writing the script", 10)
    try:
        r = structured.generate(Script, TASK, passages, role="answer", max_tokens=5000, temperature=0.4)
    except structured.StructuredError as e:
        raise jobs.UserFacingError(f"Could not write the overview right now ({e}). Try again later.") from e
    if not r.verified:
        raise jobs.UserFacingError("Could not check the script against the document right now. Try again later.")
    script: Script = r.data  # type: ignore[assignment]

    def cites(item: Cited) -> list[dict]:
        return [{"chunk_id": passages[c - 1]["chunk_id"], "page": passages[c - 1]["page"]}
                for c in item.cites if 1 <= c <= len(passages)]

    exchanges = [e for e in script.exchanges if _clean(e.question) and _clean(e.answer)][:MAX_EXCHANGES]
    if len(exchanges) < MIN_EXCHANGES:
        raise jobs.UserFacingError("Not enough of the script could be checked against the document to make an overview.")

    title = _title(doc.filename)
    lines = [{"speaker": "host", "text": f"Welcome. In the next few minutes we'll walk through {title}, "
                                         "using only what the document itself says.", "cites": [], "support": None}]
    for e in exchanges:
        lines.append({"speaker": "host", "text": _clean(e.question), "cites": [], "support": None})
        lines.append({"speaker": "guest", "text": _clean(e.answer), "cites": cites(e), "support": e.support})
    lines.append({"speaker": "host", "text": "That's the overview. Every point you heard is linked to its passage "
                                             "in the transcript.", "cites": [], "support": None})

    report("Recording the voices", 40)
    t0 = time.monotonic()
    audio, times = speech.synthesize([(ln["speaker"], ln["text"]) for ln in lines],
                                     on_line=lambda i, n: report(f"Recording the voices ({i}/{n})", 40 + int(55 * i / n)))
    synth_s = round(time.monotonic() - t0, 1)
    for ln, (start, end) in zip(lines, times, strict=True):
        ln["start"], ln["end"] = start, end
    path = artifacts.file_path(doc.id, "audio", uuid.uuid4().hex, "mp3")
    Path(path).write_bytes(speech.to_mp3(audio))
    duration = round(len(audio) / speech.SAMPLE_RATE, 1)
    words = sum(len(ln["text"].split()) for ln in lines)
    payload = {
        "title": title,
        "duration_s": duration,
        "voices": dict(speech.VOICES),
        "lines": lines,
        "stats": {"passages": len(passages), "of": len(chunks), "exchanges": len(exchanges),
                  "dropped_uncited": r.dropped_uncited, "dropped_unsupported": r.dropped_unsupported,
                  "words": words, "synthesis_s": synth_s},
    }
    report("Done", 100)
    return jobs.BuildOutput(payload=payload, models=r.models + ["kokoro-82m-v1.0-int8"], file_path=path)


@artifacts.register("audio", version=VERSION, feature="audio_overview", est_tokens=12000)
def build_audio(doc, params, report):
    return build(doc, report)
