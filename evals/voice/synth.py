"""
T3 step 1: speak every benchmark question in several voices (Kokoro, open weights, Apache-2.0).

Runs in its own small environment so the backend stays free of TTS dependencies:

    python -m venv .voice-venv && .voice-venv/Scripts/pip install kokoro-onnx soundfile
    # model files: kokoro-v1.0.int8.onnx + voices-v1.0.bin from github.com/thewh1teagle/kokoro-onnx/releases
    .voice-venv/Scripts/python evals/voice/synth.py --models <dir with the two files> [--lang en|hi]

Writes evals/voice/.audio/<lang>/<question id>-<voice>.wav (git-ignored), skipping clips that exist, so
an interrupted run resumes. Noise is added later by run.py, so one synthesis serves every condition.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE.parent / "benchmark" / "questions.jsonl"

# US and UK, female and male: different accents and pitches for the speech-to-text step.
VOICES = {
    "en": {"af_heart": "en-us", "am_michael": "en-us", "bf_emma": "en-gb", "bm_george": "en-gb"},
    "hi": {"hf_alpha": "hi", "hm_omega": "hi"},
}


def main() -> None:
    import soundfile as sf
    from kokoro_onnx import Kokoro

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="folder with kokoro-v1.0.int8.onnx and voices-v1.0.bin")
    ap.add_argument("--lang", default="en", choices=sorted(VOICES))
    ap.add_argument("--questions", default=None, help="jsonl with id + question (default: the benchmark; hi: questions_hi.jsonl)")
    args = ap.parse_args()

    src = Path(args.questions) if args.questions else (HERE / "questions_hi.jsonl" if args.lang == "hi" else QUESTIONS)
    questions = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = HERE / ".audio" / args.lang
    out.mkdir(parents=True, exist_ok=True)
    models = Path(args.models)
    k = Kokoro(str(models / "kokoro-v1.0.int8.onnx"), str(models / "voices-v1.0.bin"))

    todo = [(q, v, lang) for q in questions for v, lang in VOICES[args.lang].items() if not (out / f"{q['id']}-{v}.wav").exists()]
    print(f"{len(todo)} clips to synthesise ({len(questions)} questions x {len(VOICES[args.lang])} voices)", flush=True)
    t0 = time.perf_counter()
    for i, (q, voice, lang) in enumerate(todo, 1):
        samples, sr = k.create(q["question"], voice=voice, speed=1.0, lang=lang)
        sf.write(out / f"{q['id']}-{voice}.wav", samples, sr)
        if i % 10 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} ({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
