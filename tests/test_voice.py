"""T1: speech to text (Groq Whisper, fallback, quota, limits) and spoken answers (short, plain; typed unchanged)."""

import uuid

import openai
import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import conversation, quota, voice
from services.llm import build_messages

init_db()
H = {"X-Client-Id": "voice-client"}


class FakeTranscriptions:
    def __init__(self, outcomes):
        self.outcomes, self.models = list(outcomes), []

    def create(self, model, file, response_format, temperature, **kw):
        self.models.append(model)
        self.prompts = getattr(self, "prompts", []) + [kw.get("prompt")]
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


class FakeClient:
    def __init__(self, outcomes):
        self.audio = type("A", (), {})()
        self.audio.transcriptions = FakeTranscriptions(outcomes)


def _fake(monkeypatch, *outcomes):
    client = FakeClient(outcomes)
    monkeypatch.setattr(voice, "_client", lambda: client)
    return client.audio.transcriptions


def _rate_limited():
    import httpx

    return openai.RateLimitError("slow down", response=httpx.Response(429, request=httpx.Request("POST", "http://x")), body=None)


def test_transcribe_returns_text_language_code_and_meters_audio(monkeypatch):
    fake = _fake(monkeypatch, {"text": " What was revenue? ", "language": "English", "duration": 3.2})
    before = quota.used("audio_seconds")
    r = voice.transcribe(b"audio-bytes")
    assert r == {"text": "What was revenue?", "language": "en", "duration": 3.2, "model": "whisper-large-v3-turbo"}
    assert quota.used("audio_seconds") == before + 10           # Groq bills at least 10 s
    assert fake.models == ["whisper-large-v3-turbo"]


def test_hindi_is_detected_and_the_second_model_covers_a_rate_limit(monkeypatch):
    fake = _fake(monkeypatch, _rate_limited(), {"text": "आय कितनी थी?", "language": "Hindi", "duration": 2.0})
    r = voice.transcribe(b"audio-bytes")
    assert r["language"] == "hi" and r["model"] == "whisper-large-v3"
    assert fake.models == ["whisper-large-v3-turbo", "whisper-large-v3"]


def test_noise_and_echo_are_dropped_not_sent_as_questions(monkeypatch):
    # what Whisper made of room noise and the answer's own voice on 8 Dec: dropped, so hands-free keeps listening
    _fake(monkeypatch, {"text": "Ainda, cara, a joelha, a notenha, bote, documento.", "language": "Portuguese", "duration": 2.1})
    assert voice.transcribe(b"audio-bytes")["text"] == ""
    seg = {"start": 0, "end": 2, "no_speech_prob": 0.1}
    _fake(monkeypatch, {"text": "Thank you.", "language": "English", "duration": 2.0, "segments": [{**seg, "avg_logprob": -1.4}]})
    assert voice.transcribe(b"audio-bytes")["text"] == ""          # low confidence
    _fake(monkeypatch, {"text": "Thank you.", "language": "English", "duration": 2.0, "segments": [{**seg, "avg_logprob": -0.4, "no_speech_prob": 0.9}]})
    assert voice.transcribe(b"audio-bytes")["text"] == ""          # Whisper's own "probably not speech"
    _fake(monkeypatch, {"text": "What was revenue?", "language": "English", "duration": 2.0, "segments": [{**seg, "avg_logprob": -0.3}]})
    assert voice.transcribe(b"audio-bytes")["text"] == "What was revenue?"


def test_clear_errors(monkeypatch):
    with pytest.raises(voice.VoiceError) as e:
        voice.transcribe(b"")
    assert e.value.status == 400
    with pytest.raises(voice.VoiceError) as e:
        voice.transcribe(b"x" * (voice.MAX_BYTES + 1))
    assert e.value.status == 413
    _fake(monkeypatch, _rate_limited(), _rate_limited())
    with pytest.raises(voice.VoiceError) as e:
        voice.transcribe(b"audio")
    assert e.value.status == 503 and "Type your question" in str(e.value)
    monkeypatch.setattr(voice.quota, "allow", lambda *a, **k: False)
    with pytest.raises(voice.VoiceError) as e:
        voice.transcribe(b"audio")
    assert e.value.status == 429


def test_endpoint_and_feature_flag(monkeypatch):
    _fake(monkeypatch, {"text": "What was revenue?", "language": "English", "duration": 2.0})
    c = TestClient(app)
    r = c.post("/api/voice/transcribe", files={"audio": ("q.webm", b"abc", "audio/webm")}, headers=H)
    assert r.status_code == 200 and r.json()["text"] == "What was revenue?"
    assert c.get("/api/features").json()["features"]["voice"] is True
    monkeypatch.setenv("FEATURE_VOICE", "0")
    assert c.post("/api/voice/transcribe", files={"audio": ("q.webm", b"abc", "audio/webm")}, headers=H).status_code == 404


CHUNKS = [{"chunk": "Revenue was 48.2 million dollars.", "page": 1, "chunk_id": 0}]


def test_spoken_rule_only_for_voice_questions():
    typed = conversation.prepare_turn("What was revenue?", [])
    spoken = conversation.prepare_turn("What was revenue?", [])
    spoken.spoken = True
    typed_prompt = build_messages(typed.question, CHUNKS, "balanced", turn=typed)[0][-1]["content"]
    spoken_prompt = build_messages(spoken.question, CHUNKS, "concise", turn=spoken)[0][-1]["content"]
    assert "read aloud" not in typed_prompt
    assert "read aloud" in spoken_prompt and "2-3 sentences" in spoken_prompt


def test_agent_answer_is_spoken_when_asked_by_voice(monkeypatch):
    from services import graph_agent

    captured = {}

    def fake_stream(role, messages, **kw):
        captured["prompt"] = messages[-1]["content"]
        yield "Revenue was 48.2 million [1]."

    monkeypatch.setattr(graph_agent, "stream_text", fake_stream)
    monkeypatch.setattr(graph_agent, "_emit", lambda e: None)
    q = "What was revenue?"
    graph_agent.answer({"question": q, "sub_questions": [q], "evidence": {q: CHUNKS}, "history": [], "spoken": True})
    assert "read aloud" in captured["prompt"]


def test_voice_flag_reaches_the_chat_pipeline(monkeypatch):
    """A voice question is answered concisely with the spoken rule (smalltalk path skipped by asking a real question)."""
    import routers.chat as chat

    seen = {}

    def fake_build(question, chunks, response_mode="balanced", fence=None, turn=None):
        seen["mode"], seen["spoken"] = response_mode, turn.spoken
        raise RuntimeError("stop here")

    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="q.txt", file_type="txt", status="indexed", client_id=H["X-Client-Id"])
    db.add(d)
    db.commit()
    doc_id = d.id
    db.close()
    monkeypatch.setattr(chat, "build_messages", fake_build)
    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: CHUNKS)
    with pytest.raises(RuntimeError):
        TestClient(app).post("/api/chat/", json={"query": "What was revenue?", "document_id": doc_id, "voice": True}, headers=H)
    assert seen == {"mode": "concise", "spoken": True}


def test_document_vocabulary_keeps_codes_and_drops_furniture():
    from services import vocabulary

    chunks = ["GOVERN 4.2 requires teams to document risks. GOVERN 4.2 also covers AI RMF roles.",
              "Table 3 lists MEASURE 2.11 and MEASURE 2.11 again. The SOC 2 Type II audit, SOC 2 again.",
              "Page 12 Risk 4 Table 3 Atlas grew. Atlas leads. The AI RMF and the AI RMF profiles."]
    terms = vocabulary.terms_from_text(chunks)
    assert {"GOVERN 4.2", "MEASURE 2.11", "SOC 2", "AI RMF", "Type II"} <= set(terms)
    assert not any(t.startswith(("Table", "Page")) for t in terms) and "Risk 4" not in terms
    prompt = vocabulary.prompt_for("Q3 review", terms)
    assert prompt.startswith("A question about Q3 review. Terms: ") and len(prompt) <= vocabulary.MAX_CHARS + 1


def test_transcription_is_biased_toward_the_open_document(monkeypatch):
    from services import vocabulary

    fake = _fake(monkeypatch, {"text": "What does GOVERN 4.2 require?", "language": "English", "duration": 2.0},
                 {"text": "x", "language": "English", "duration": 2.0})
    monkeypatch.setattr(vocabulary, "document_prompt", lambda doc_id, title: f"A question about {title}. Terms: GOVERN 4.2.")
    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="rmf.pdf", file_type="pdf", status="indexed", client_id=H["X-Client-Id"])
    db.add(d)
    db.commit()
    doc_id = d.id
    db.close()
    c = TestClient(app)
    c.post("/api/voice/transcribe", files={"audio": ("q.webm", b"abc", "audio/webm")}, data={"doc_id": doc_id}, headers=H)
    assert fake.prompts[-1] == "A question about rmf.pdf. Terms: GOVERN 4.2."
    # Someone else's document is never used as context.
    c.post("/api/voice/transcribe", files={"audio": ("q.webm", b"abc", "audio/webm")}, data={"doc_id": doc_id},
           headers={"X-Client-Id": "stranger"})
    assert fake.prompts[-1] is None
