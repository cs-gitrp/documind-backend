"""
S6 audio overview eval: build real overviews for the benchmark documents (services/audio_overview.build: script by the
"answer" model, every exchange verified, Kokoro on the CPU) and measure

  exchanges kept / dropped   what survived verification
  length                     words and seconds of audio; the target is 3-5 minutes (about 450-650 words)
  synthesis speed            seconds of CPU per second of audio
  word error rate            Groq Whisper's transcript of the MP3 against the script: does the audio say what the
                             transcript shows? (numbers, names and acronyms are where TTS goes wrong)

    python -m evals.audio.run            # writes evals/audio/results.json
"""

from __future__ import annotations

import io
import json
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from evals.benchmark import (
    run as bench,  # noqa: E402  (points INDEX_DIR at the benchmark's indexes)
)

DOCS = ["northwind-q3-2026.txt", "nist-ai-rmf-1.0.pdf", "nist-csf-2.0.pdf"]


def transcribe(mp3: bytes) -> tuple[str, str]:
    """The whole overview through Groq Whisper (the app's client, without its one-minute question cap)."""
    from services import voice

    client = voice._client()
    last = None
    for model in voice.MODELS:
        try:
            r = client.audio.transcriptions.create(model=model, file=("overview.mp3", io.BytesIO(mp3)), temperature=0.0)
            return r.text, model
        except Exception as e:  # noqa: BLE001 — try the next model, report the last error
            last = e
    raise RuntimeError(f"no Whisper model answered: {last}")


def main() -> None:
    from evals.voice.run import wer
    from services import audio_overview

    bench.build_indexes()
    rows = []
    for name in DOCS:
        doc = types.SimpleNamespace(id=bench.doc_id(name), filename=name)
        t0 = time.monotonic()
        try:
            out = audio_overview.build(doc, lambda *a, **k: None)
        except Exception as e:  # noqa: BLE001 — a user-facing refusal is a result too
            rows.append({"doc": name, "error": str(e)[:300]})
            print(name, "failed:", e, flush=True)
            continue
        p = out.payload
        script = " ".join(ln["text"] for ln in p["lines"])
        mp3 = Path(out.file_path).read_bytes()
        heard, whisper = transcribe(mp3)
        row = {"doc": name, "exchanges": p["stats"]["exchanges"], "dropped_unsupported": p["stats"]["dropped_unsupported"],
               "dropped_uncited": p["stats"]["dropped_uncited"], "words": p["stats"]["words"], "audio_s": p["duration_s"],
               "synthesis_s": p["stats"]["synthesis_s"], "realtime_factor": round(p["stats"]["synthesis_s"] / p["duration_s"], 2),
               "wer": round(wer(script, heard), 4), "whisper": whisper, "models": out.models,
               "total_s": round(time.monotonic() - t0, 1), "mp3_kb": round(len(mp3) / 1024)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    ok = [r for r in rows if "error" not in r]
    summary = {"docs": len(rows), "built": len(ok)}
    if ok:
        summary |= {"mean_wer": round(sum(r["wer"] for r in ok) / len(ok), 4),
                    "audio_minutes": [round(r["audio_s"] / 60, 1) for r in ok],
                    "realtime_factor_mean": round(sum(r["realtime_factor"] for r in ok) / len(ok), 2),
                    "exchanges": [r["exchanges"] for r in ok]}
    (HERE / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
