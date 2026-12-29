"""S6 audio overview (services/audio_overview.py, services/speech.py), without the LLM or the speech model."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from services import audio_overview, jobs, speech, structured
from services.audio_overview import Exchange, Script

PASSAGES = [{"chunk_id": i, "page": i + 1, "chunk": f"Passage {i} text."} for i in range(4)]
DOC = types.SimpleNamespace(id="doc-audio-test", filename="Quarterly_review-2026.pdf")


@pytest.fixture
def no_models(monkeypatch, tmp_path):
    import config
    from services import brief

    monkeypatch.setattr(config, "INDEX_DIR", str(tmp_path))
    monkeypatch.setattr(brief, "load_chunks", lambda doc_id, index_dir=None: PASSAGES)
    monkeypatch.setattr(brief, "_spread", lambda chunks, n: chunks)
    monkeypatch.setattr(audio_overview.artifacts, "file_path",
                        lambda doc_id, kind, aid, ext: str(tmp_path / f"{doc_id}__{kind}__{aid}.{ext}"))
    spoken = []

    def fake_synthesize(lines, pause_s=0.35, on_line=None):
        spoken.extend(lines)
        times, t = [], 0.0
        for i, _ in enumerate(lines):
            times.append((round(t, 2), round(t + 1.0, 2)))
            t += 1.0 + pause_s
            if on_line:
                on_line(i + 1, len(lines))
        return np.zeros(int(speech.SAMPLE_RATE * t), dtype=np.float32), times

    monkeypatch.setattr(speech, "synthesize", fake_synthesize)
    return spoken


def _result(exchanges, verified=True):
    return structured.Result(data=Script(exchanges=exchanges), models=["fake:model"], verified=verified, dropped_unsupported=1)


def _exchange(i, cites=(1,)):
    return Exchange(question=f"What about point {i}?", answer=f"Point {i} is in the **document** [{i}].", cites=list(cites), support="yes")


def test_an_overview_is_a_cited_timed_two_voice_conversation_saved_as_mp3(no_models, monkeypatch):
    monkeypatch.setattr(structured, "generate", lambda *a, **k: _result([_exchange(i, cites=(i % 4 + 1,)) for i in range(6)]))
    out = audio_overview.build(DOC, lambda *a, **k: None)
    lines = out.payload["lines"]
    assert lines[0]["speaker"] == "host" and "Quarterly review 2026" in lines[0]["text"] and lines[0]["cites"] == []
    assert lines[-1]["speaker"] == "host" and lines[-1]["cites"] == []
    body = lines[1:-1]
    assert [ln["speaker"] for ln in body] == ["host", "guest"] * 6
    assert all(ln["cites"] == [] for ln in body[0::2])                    # questions state nothing
    assert all(ln["cites"] and ln["support"] == "yes" for ln in body[1::2])  # every answer cites a passage
    assert body[1]["cites"] == [{"chunk_id": 0, "page": 1}]                # citation 1 = the first passage
    assert body[1]["text"] == "Point 0 is in the document."               # no markdown or [n] read aloud
    assert all(ln["end"] > ln["start"] for ln in lines) and lines[1]["start"] >= lines[0]["end"]
    head = Path(out.file_path).read_bytes()[:3]
    assert head == b"ID3" or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")   # an MP3 (tag or frame sync)
    assert out.payload["stats"]["exchanges"] == 6 and out.payload["stats"]["dropped_unsupported"] == 1
    assert "kokoro-82m-v1.0-int8" in out.models


def test_no_audio_is_made_from_a_script_nobody_could_check(no_models, monkeypatch):
    monkeypatch.setattr(structured, "generate", lambda *a, **k: _result([_exchange(i) for i in range(6)], verified=False))
    with pytest.raises(jobs.UserFacingError, match="Could not check the script"):
        audio_overview.build(DOC, lambda *a, **k: None)
    assert no_models == []                                               # nothing was synthesised


def test_too_few_checked_exchanges_is_a_clear_failure(no_models, monkeypatch):
    monkeypatch.setattr(structured, "generate", lambda *a, **k: _result([_exchange(i) for i in range(2)]))
    with pytest.raises(jobs.UserFacingError, match="Not enough of the script"):
        audio_overview.build(DOC, lambda *a, **k: None)


def test_a_question_and_its_answer_are_checked_together():
    e = _exchange(1)
    assert e.claim() == "What about point 1? Point 1 is in the **document** [1]."


def test_a_model_download_that_fails_its_checksum_is_refused(tmp_path, monkeypatch):
    def fake_download(url, path):
        Path(path).write_bytes(b"not the model")

    monkeypatch.setattr(speech.urllib.request, "urlretrieve", fake_download)
    with pytest.raises(RuntimeError, match="failed its checksum"):
        speech._fetch("kokoro-v1.0.int8.onnx", speech.FILES["kokoro-v1.0.int8.onnx"], tmp_path)
    assert list(tmp_path.iterdir()) == []                                # the partial file is gone


def test_a_model_already_downloaded_is_reused(tmp_path, monkeypatch):
    import hashlib

    (tmp_path / "small.bin").write_bytes(b"abc")
    monkeypatch.setattr(speech.urllib.request, "urlretrieve", lambda *a: pytest.fail("downloaded again"))
    assert speech._fetch("small.bin", hashlib.sha256(b"abc").hexdigest(), tmp_path) == tmp_path / "small.bin"


def test_the_voice_uses_only_the_cpus_it_is_allowed(tmp_path, monkeypatch):
    """The live Space shows the host's cores: a thread for each made an overview take over 6 minutes (29 Dec 2026)."""
    import onnxruntime

    opened = {}

    def session(path, options=None, providers=None):
        opened["threads"] = options.intra_op_num_threads if options else 0        # 0: one per core of the host
        return "session"

    kokoro = types.SimpleNamespace(from_session=lambda s, voices: (s, voices))
    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=kokoro))
    monkeypatch.setattr(onnxruntime, "InferenceSession", session)
    monkeypatch.setattr(speech, "_fetch", lambda name, sha, folder: tmp_path / name)
    monkeypatch.setattr(speech, "_engine", None)
    monkeypatch.setenv("CPU_THREADS", "2")
    assert speech.engine()[0] == "session" and opened["threads"] == 2


def test_every_model_we_open_is_told_how_many_threads_to_use():
    """A model opened without options takes one thread per core of the host. Look for the next one before it is live."""
    import re

    for path in (Path(speech.__file__).parent).rglob("*.py"):
        for call in re.findall(r"ort\.InferenceSession\(.+", path.read_text(encoding="utf-8")):
            assert "opts" in call, f"{path.name}: {call}"
