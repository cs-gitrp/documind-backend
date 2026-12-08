"""
T1/T2 speech to text (PRD §5.1, TRD §6 T1).

Groq's hosted Whisper (free tier: ~28,800 audio-seconds a day) turns a recorded question into text and
reports its language, which T4 uses to answer in Hindi. whisper-large-v3-turbo first, whisper-large-v3 as
the fallback (separate rate limits). Audio seconds are metered against the daily budget (services/quota.py).
Measured on 4 Dec 2026: a 5 s English question transcribed word for word in 0.3-0.7 s.
"""

from __future__ import annotations

import io
import logging
import os

import openai

from services import features, quota

logger = logging.getLogger(__name__)
features.register("voice", default=True)

MODELS = ("whisper-large-v3-turbo", "whisper-large-v3")
MAX_BYTES = 10 * 1024 * 1024        # a spoken question is a few hundred KB; Groq's free cap is 25 MB
MAX_SECONDS = 90
EST_SECONDS = 15                    # budget check before we know the real duration

# Whisper reports language names; the app uses ISO codes.
LANGUAGES = {"english": "en", "hindi": "hi", "urdu": "ur", "marathi": "mr", "bengali": "bn", "tamil": "ta",
             "telugu": "te", "gujarati": "gu", "punjabi": "pa", "kannada": "kn", "malayalam": "ml", "nepali": "ne",
             "spanish": "es", "french": "fr", "german": "de"}


class VoiceError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _client() -> openai.OpenAI:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise VoiceError(503, "Voice input isn't set up on this server.")
    return openai.OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", timeout=30, max_retries=0)


def _noise(data: dict, lang: str) -> bool:
    """
    Whisper invents words from silence, room noise or the answer's own voice coming back through the mic
    (seen 8 Dec: "Ainda, cara, a joelha…" labelled Portuguese). Treat a clip as noise when Whisper itself says
    it's probably not speech or isn't confident, or when it's in a language DocuMind doesn't handle.
    Thresholds are Whisper's own defaults for "no speech" (0.6) and "low confidence" (-1.0).
    """
    if lang and lang not in LANGUAGES:
        return True
    segs = [s for s in data.get("segments") or [] if isinstance(s, dict)]
    if not segs:
        return False
    total = sum(max(float(s.get("end", 0)) - float(s.get("start", 0)), 0.01) for s in segs)
    logprob = sum(float(s.get("avg_logprob", 0)) * max(float(s.get("end", 0)) - float(s.get("start", 0)), 0.01) for s in segs) / total
    silent = all(float(s.get("no_speech_prob", 0)) > 0.6 for s in segs)
    return silent or logprob < -1.0


def transcribe(audio: bytes, filename: str = "question.webm", prompt: str | None = None) -> dict:
    """
    {"text", "language" (ISO code or None), "duration" (s), "model"}; VoiceError on failure.
    `prompt`: the document's own terms (services/vocabulary.py), so identifiers like "GOVERN 4.2" survive.
    """
    if not audio:
        raise VoiceError(400, "No audio received.")
    if len(audio) > MAX_BYTES:
        raise VoiceError(413, "That recording is too long. Keep a question under a minute.")
    if not quota.allow("audio_seconds", EST_SECONDS):
        raise VoiceError(429, "Today's free voice capacity is used up. It resets at 00:00 UTC; typing still works.")
    client = _client()
    last: Exception | None = None
    for model in MODELS:
        try:
            r = client.audio.transcriptions.create(model=model, file=(filename, io.BytesIO(audio)),
                                                   response_format="verbose_json", temperature=0.0,
                                                   **({"prompt": prompt} if prompt else {}))
        except (openai.RateLimitError, openai.APIStatusError, openai.APIConnectionError, openai.APITimeoutError) as e:
            logger.warning("whisper %s failed: %s", model, e)
            last = e
            continue
        data = r.model_dump() if hasattr(r, "model_dump") else dict(r)
        duration = float(data.get("duration") or 0)
        quota.add("audio_seconds", max(duration, 10))   # Groq bills at least 10 s per request
        if duration > MAX_SECONDS:
            raise VoiceError(413, "That recording is too long. Keep a question under a minute.")
        lang = (data.get("language") or "").strip().lower()
        text = (data.get("text") or "").strip()
        if text and _noise(data, lang):
            logger.info("whisper heard noise (%s, %.1fs): dropped", lang or "?", duration)
            text = ""
        return {"text": text, "language": LANGUAGES.get(lang, lang[:2] or None),
                "duration": round(duration, 2), "model": model}
    raise VoiceError(503, "Voice input is unavailable right now. Type your question instead.") from last
