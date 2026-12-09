"""
T3 voice parity: do spoken questions work as well as typed ones? (PRD §5.1 T3: within 3 points.)

For every benchmark question spoken by every voice (synth.py), clean and with background noise:
  1. transcribe with the production speech-to-text (services/voice.py, Groq Whisper)
  2. word error rate against the typed question
  3. retrieval with the production config on the transcript: Hit@1, Hit@5, MRR@5 vs the typed question,
     averaged over voices per question, with paired-bootstrap 95% intervals
  4. answers (--answers): for questions whose transcript differs from the typed text, answer both and judge
     both with the same judge in the same run; identical text gives an identical pipeline input, so it can't
     differ and isn't re-judged

    python -m evals.voice.run [--lang en] [--answers]

Transcripts are cached in .cache/ (resumable; Whisper's free tier allows 20 requests a minute).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import statistics
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results.json"
CONDITIONS = {"clean": None, "noisy": 10.0}      # SNR in dB for white noise
MIN_GAP = 3.3                                    # seconds between Whisper calls (< 20/min)


# ── Audio ────────────────────────────────────────────────────────────────

def _read(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, n, width = w.getframerate(), w.getnframes(), w.getsampwidth()
        raw = w.readframes(n)
    assert width == 2, "synth.py writes 16-bit PCM"
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0, sr


def _wav(samples: np.ndarray, sr: int) -> bytes:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def with_noise(samples: np.ndarray, snr_db: float | None, seed: int) -> np.ndarray:
    if snr_db is None:
        return samples
    rng = np.random.default_rng(seed)
    signal_power = float(np.mean(samples ** 2)) or 1e-9
    noise = rng.normal(0, np.sqrt(signal_power / (10 ** (snr_db / 10))), samples.shape).astype(np.float32)
    return samples + noise


# ── Text ─────────────────────────────────────────────────────────────────

def words(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text).lower().replace("‑", "-")
    t = re.sub(r"[-–—/]", " ", t)
    t = re.sub(r"[^\w\s']", " ", t)
    return [w.strip("'") for w in t.split() if w.strip("'")]


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


# ── Steps ────────────────────────────────────────────────────────────────

def transcribe_all(questions: list[dict], lang: str, voices: list[str], bias: bool = True) -> dict:
    """bias: give Whisper each document's own terms, as production does (services/vocabulary.py)."""
    from evals.benchmark import run as bench
    from services import vocabulary, voice

    cache_path = HERE / ".cache" / f"transcripts-{lang}{'' if bias else '-nobias'}.json"
    cache_path.parent.mkdir(exist_ok=True)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    audio_dir = HERE / ".audio" / lang
    last = 0.0
    todo = [(q, v, c) for q in questions for v in voices for c in CONDITIONS if f"{q['id']}-{v}-{c}" not in cache]
    print(f"{len(todo)} clips to transcribe", flush=True)
    for i, (q, v, cond) in enumerate(todo, 1):
        path = audio_dir / f"{q['id']}-{v}.wav"
        if not path.exists():
            continue
        samples, sr = _read(path)
        audio = _wav(with_noise(samples, CONDITIONS[cond], seed=hash((q["id"], v)) % 2**32), sr)
        wait = MIN_GAP - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(5):
            try:
                last = time.monotonic()
                t = time.perf_counter()
                prompt = vocabulary.document_prompt(bench.doc_id(q["doc"]), q["doc"], str(bench.INDEX_DIR)) if bias else None
                r = voice.transcribe(audio, f"{q['id']}.wav", prompt)
                cache[f"{q['id']}-{v}-{cond}"] = {"text": r["text"], "language": r["language"], "ms": round((time.perf_counter() - t) * 1000)}
                break
            except voice.VoiceError as e:
                print(f"  {q['id']} {v} {cond}: {e} (retry {attempt + 1})", flush=True)
                time.sleep(20 * (attempt + 1))
        if i % 20 == 0 or i == len(todo):
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  {i}/{len(todo)}", flush=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache


def retrieval_parity(questions: list[dict], transcripts: dict, voices: list[str]) -> dict:
    from evals.benchmark import run as bench
    from evals.benchmark.corpus_utils import paired_bootstrap

    answerable = [q for q in questions if q["evidence"]]
    typed = {q["id"]: bench.score(q, bench.retrieve(bench.PRODUCTION_CONFIG, q, None)) for q in answerable}
    out: dict = {"n_questions": len(answerable), "typed": {m: round(statistics.mean(typed[q["id"]][m] for q in answerable), 4)
                                                          for m in ("hit@1", "hit@5", "mrr@5")}}
    for cond in CONDITIONS:
        per_q: dict[str, dict[str, float]] = {}
        for q in answerable:
            scores = []
            for v in voices:
                t = transcripts.get(f"{q['id']}-{v}-{cond}")
                if t:
                    scores.append(bench.score(q, bench.retrieve(bench.PRODUCTION_CONFIG, {**q, "question": t["text"]}, None)))
            if scores:
                per_q[q["id"]] = {m: statistics.mean(s[m] for s in scores) for m in ("hit@1", "hit@5", "mrr@5")}
        ids = [q["id"] for q in answerable if q["id"] in per_q]
        out[cond] = {}
        for m in ("hit@1", "hit@5", "mrr@5"):
            spoken, base = [per_q[i][m] for i in ids], [typed[i][m] for i in ids]
            out[cond][m] = {"spoken": round(statistics.mean(spoken), 4), "typed": round(statistics.mean(base), 4),
                            **paired_bootstrap(spoken, base)}
    return out


def answer_parity(questions: list[dict], transcripts: dict, voices: list[str], cond: str = "clean") -> dict:
    """Answer + judge typed and spoken text for questions where speech-to-text changed the words."""
    from evals.benchmark import answers
    from evals.benchmark.corpus_utils import paired_bootstrap

    # Separate caches: this eval's judge may differ from the published benchmark's, so they never mix.
    a_cache, j_cache = answers.Cache("voice-answers.json"), answers.Cache("voice-judgements.json")
    typed_c, spoken_c, judged = [], [], []
    for q in questions:
        variants = {t["text"] for v in voices if (t := transcripts.get(f"{q['id']}-{v}-{cond}")) and words(t["text"]) != words(q["question"])}
        if not variants:
            continue
        base = answers.score_one(q, answers.judge(q, answers.answer(q, answers.bench.PRODUCTION_CONFIG, a_cache), j_cache).get("verdict"))
        alts = []
        for text in sorted(variants):
            qv = {**q, "question": text}
            alts.append(answers.score_one(qv, answers.judge(qv, answers.answer(qv, answers.bench.PRODUCTION_CONFIG, a_cache), j_cache).get("verdict")))
        key = "correctness" if q["evidence"] else "groundedness"
        if key in base and all(key in a for a in alts):
            typed_c.append(base[key])
            spoken_c.append(statistics.mean(a[key] for a in alts))
            judged.append({"id": q["id"], "typed": q["question"], "spoken": sorted(variants), "typed_score": base[key],
                           "spoken_score": round(spoken_c[-1], 3), "metric": key})
    out = {"questions_with_changed_text": len(judged), "rows": judged}
    if typed_c:
        out.update({"typed": round(statistics.mean(typed_c), 4), "spoken": round(statistics.mean(spoken_c), 4),
                    **paired_bootstrap(spoken_c, typed_c)})
    return out


def bias_effect(questions: list[dict], lang: str, voices: list[str], seed: int = 0) -> dict | None:
    """Paired per-question WER change from the document vocabulary (biased minus unbiased), 95% bootstrap CI."""
    cache = HERE / ".cache"
    a, b = cache / f"transcripts-{lang}-nobias.json", cache / f"transcripts-{lang}.json"
    if not (a.exists() and b.exists()):
        return None
    plain, biased = json.loads(a.read_text(encoding="utf-8")), json.loads(b.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    out: dict = {}
    for cond in CONDITIONS:
        diffs = []
        for q in questions:
            keys = [k for v in voices if (k := f"{q['id']}-{v}-{cond}") in plain and k in biased]
            if keys:
                diffs.append(statistics.mean(wer(q["question"], biased[k]["text"]) - wer(q["question"], plain[k]["text"]) for k in keys))
        d = np.array(diffs)
        boots = rng.choice(d, size=(5000, len(d))).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[cond] = {"wer_change": round(float(d.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
                     "significant": bool(hi < 0 or lo > 0), "questions_better": int((d < 0).sum()), "questions_worse": int((d > 0).sum())}
    return out


def main() -> None:
    from evals.benchmark import run as bench  # isort: skip  (points INDEX_DIR at the benchmark's indexes first)
    import config  # noqa: F401  # isort: skip

    from evals.voice.synth import VOICES

    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--answers", action="store_true", help="also answer + judge questions whose transcript changed")
    ap.add_argument("--no-bias", action="store_true", help="transcribe without the document's vocabulary (comparison)")
    args = ap.parse_args()

    src = HERE / "questions_hi.jsonl" if args.lang == "hi" else bench.BENCH / "questions.jsonl"
    questions = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    voices = list(VOICES[args.lang])
    bench.build_indexes()
    transcripts = transcribe_all(questions, args.lang, voices, bias=not args.no_bias)

    report: dict = {"lang": args.lang, "voices": voices, "conditions": {k: ("clean" if v is None else f"white noise, SNR {v:g} dB") for k, v in CONDITIONS.items()},
                    "stt_model": "groq whisper-large-v3-turbo (fallback whisper-large-v3)",
                    "document_vocabulary": not args.no_bias}
    report["wer"] = {}
    for cond in CONDITIONS:
        report["wer"][cond] = {v: round(statistics.mean(wer(q["question"], transcripts[k]["text"]) for q in questions
                                                        if (k := f"{q['id']}-{v}-{cond}") in transcripts), 4) for v in voices}
        report["wer"][cond]["all"] = round(statistics.mean(report["wer"][cond][v] for v in voices), 4)
        exact = [words(q["question"]) == words(transcripts[k]["text"]) for q in questions for v in voices if (k := f"{q['id']}-{v}-{cond}") in transcripts]
        report["wer"][cond]["exact_rate"] = round(sum(exact) / len(exact), 4)
    if args.lang == "en":
        report["retrieval"] = retrieval_parity(questions, transcripts, voices)
        if args.answers:
            from services import llm_router

            report["answers"] = answer_parity(questions, transcripts, voices)
            report["answers"]["judge"] = ", ".join(f"{p}" for p in llm_router.enabled_providers())
    if not args.no_bias and (effect := bias_effect(questions, args.lang, voices)):
        report["vocabulary_effect"] = effect
    report["stt_ms_p50"] = int(statistics.median(t["ms"] for t in transcripts.values()))
    OUT.with_name(f"results-{args.lang}{'-nobias' if args.no_bias else ''}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "answers"} | ({"answers": {k: v for k, v in report["answers"].items() if k != "rows"}} if "answers" in report else {}), indent=2))


if __name__ == "__main__":
    main()
