"""
T4 Hindi and Hinglish (PRD §5.1 T4, TRD §6 T4).

Documents are English in 2.0, so a Hindi or Hinglish question is translated to English for retrieval only;
the answer is written in the user's language (Devanagari for Hindi, Latin script for Hinglish) with the
passages and citations unchanged. English questions never pass through here (their prompts are frozen).
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
# Common Hindi function words written in Latin script. Two or more in a short question = Hinglish.
_HINGLISH = re.compile(
    r"\b(kya|kyaa|hai|hain|tha|thi|the|kitna|kitni|kitne|kaise|kaisa|kaun|kab|kahan|kyu|kyun|kyon|batao|bataiye|"
    r"bata|samjhao|samjhaiye|mein|me|ka|ki|ke|ko|se|aur|ya|nahi|nahin|hota|hoti|karna|karta|karti|chahiye|"
    r"wala|wali|matlab|yeh|ye|woh|wo|iska|iski|uska|uski|sabse|kuch|bhi|toh|liye|hoga|hogi|honge|raha|rahi|rahe|"
    r"sakta|sakti|sakte|kiya|kiye|gaya|gayi|diya|diye|baare|wajah|kahte|kehta|kehti|milti|milta|lagta|lagti)\b",
    re.I,
)
# Words that are also English (or very common in English text): don't count them alone.
_AMBIGUOUS = {"me", "the", "ye", "to", "ya", "bhi", "ka"}

REFUSAL_HI = "मुझे यह जानकारी दिए गए दस्तावेज़ में नहीं मिली।"
REFUSAL_HINGLISH = "Mujhe yeh jaankari diye gaye document mein nahi mili."
REFUSALS = (REFUSAL_HI.rstrip("।"), REFUSAL_HINGLISH.rstrip(".").lower())


def detect(text: str) -> str:
    """'hi' (Devanagari), 'hinglish' (Hindi in Latin script) or 'en'."""
    # Real Hindi mixes in many English terms ("GOVERN function किन areas को address करता है?"), so a share
    # of Devanagari letters is the wrong test. English text never contains Devanagari: a word or two decides it.
    if sum(bool(_DEVANAGARI.match(c)) for c in text) >= 2:
        return "hi"
    hits = [m.group(0).lower() for m in _HINGLISH.finditer(text)]
    strong = [h for h in hits if h not in _AMBIGUOUS]
    if len(strong) >= 2 or (len(strong) >= 1 and len(hits) >= 3):
        return "hinglish"
    return "en"


def normalise(lang: str | None) -> str:
    """Client/Whisper codes -> 'hi' | 'hinglish' | 'en'."""
    lang = (lang or "").lower()
    return lang if lang in ("hi", "hinglish") else "en"


TRANSLATE_PROMPT = """Translate this question into English, for searching an English document. Keep names, numbers
and technical terms exactly as written. Return ONLY the English question, nothing else.

Question: {question}"""


def to_english(question: str) -> str:
    """English version of a Hindi/Hinglish question for retrieval; the original if translation fails."""
    from services.llm_router import AllProvidersFailed, complete

    try:
        raw, _ = complete("rewrite", [{"role": "user", "content": TRANSLATE_PROMPT.format(question=question[:600])}],
                          temperature=0.0, max_tokens=300)
    except AllProvidersFailed as e:
        logger.warning("translation failed, searching with the original wording: %s", e)
        return question
    line = next((ln.strip().strip('"') for ln in raw.splitlines() if ln.strip()), "")
    return line if 3 <= len(line) <= 600 else question


def rule(lang: str) -> str:
    """Answer-language rule added to the prompt for non-English turns ('' for English)."""
    if lang == "hi":
        return ("The user asked in Hindi. Write the whole answer in Hindi (Devanagari script), in simple, natural Hindi. "
                "Keep names, numbers, units and technical terms as the document has them where that reads naturally. "
                "Keep the [n] citations right after the sentences they support. If the passages don't contain the answer, "
                f"reply exactly: \"{REFUSAL_HI}\"")
    if lang == "hinglish":
        return ("The user asked in Hinglish (Hindi written in the Latin script). Answer in the same style: Hinglish in "
                "Latin script, simple and natural. Keep names, numbers and technical terms as the document has them. "
                "Keep the [n] citations right after the sentences they support. If the passages don't contain the answer, "
                f"reply exactly: \"{REFUSAL_HINGLISH}\"")
    return ""
