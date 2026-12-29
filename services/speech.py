"""
Server-side speech (S6 audio overview): Kokoro-82M through kokoro-onnx, on the CPU.

The model (92 MB, int8) and voices (28 MB) are the kokoro-onnx release files, downloaded once on first use
and checked against pinned SHA-256 hashes, into KOKORO_DIR (default: the Hugging Face cache, which survives
on the Space's disk like the other models). Synthesis runs in a background job, a line at a time, so a
transcript can be timed to the audio.

Licences: Kokoro weights Apache-2.0; kokoro-onnx MIT; its phonemizer (phonemizer, espeak-ng) is GPL-3. They
run on the server and aren't distributed with DocuMind, which stays MIT.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import threading
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
FILES = {
    "kokoro-v1.0.int8.onnx": "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
VOICES = {"host": "af_heart", "guest": "am_michael"}       # two clearly different voices, both high quality
SAMPLE_RATE = 24000

_engine = None
_lock = threading.Lock()


def model_dir() -> Path:
    default = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "kokoro"
    return Path(os.getenv("KOKORO_DIR", default))


def _fetch(name: str, sha: str, folder: Path) -> Path:
    path = folder / name
    if path.exists() and _sha256(path) == sha:
        return path
    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    logger.info("speech: downloading %s", name)
    urllib.request.urlretrieve(f"{RELEASE}/{name}", tmp)              # noqa: S310 — fixed https URL
    if _sha256(tmp) != sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"speech model {name} failed its checksum")
    os.replace(tmp, path)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def engine():
    """The Kokoro engine, loaded once (about 3 s); models fetched on first use."""
    global _engine
    with _lock:
        if _engine is None:
            import onnxruntime as ort
            from kokoro_onnx import Kokoro

            from services.cpu import cpu_budget

            folder = model_dir()
            paths = {name: _fetch(name, sha, folder) for name, sha in FILES.items()}
            # Kokoro would open the model with a thread for every core of the host; in a container that is allowed only
            # a few they fight over them (see services/cpu.py).
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = cpu_budget()
            session = ort.InferenceSession(str(paths["kokoro-v1.0.int8.onnx"]), opts, providers=["CPUExecutionProvider"])
            _engine = Kokoro.from_session(session, str(paths["voices-v1.0.bin"]))
        return _engine


def synthesize(lines: list[tuple[str, str]], pause_s: float = 0.35, on_line=None):
    """[(speaker, text)] -> (mono float32 audio at SAMPLE_RATE, [(start_s, end_s)] per line).
    `on_line(i, n)` is called after each line (progress)."""
    import numpy as np

    k = engine()
    pieces, times, t = [], [], 0.0
    gap = np.zeros(int(SAMPLE_RATE * pause_s), dtype=np.float32)
    for i, (speaker, text) in enumerate(lines):
        with _lock:                                                    # one synthesis at a time per process
            audio, sr = k.create(text, voice=VOICES.get(speaker, VOICES["host"]), speed=1.0, lang="en-us")
        audio = audio.astype(np.float32)
        dur = len(audio) / sr
        times.append((round(t, 2), round(t + dur, 2)))
        pieces += [audio, gap]
        t += dur + pause_s
        if on_line:
            on_line(i + 1, len(lines))
    return (np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)), times


def to_mp3(audio) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="MP3")
    return buf.getvalue()
