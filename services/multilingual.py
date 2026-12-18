"""
Documents in other languages (PRD 2.3, TRD §6 S4+).

MiniLM, the embedder every benchmark measured, is English-only: on XQuAD it found the right Hindi paragraph first
1% of the time, Arabic 1%, Chinese 12% (evals/multilingual). So a document's language is detected when it's
indexed, and a document that isn't English gets multilingual-e5-small instead (services/embeddings.py): 87-95%
same-language, 69-92% for an English question about it. English documents are untouched.

  * The choice is stored in the index's meta ("embedder", "language"), so retrieval, appended figure/table
    passages and re-indexing all use the same model for that document.
  * Retrieval on such a document is dense only: whitespace BM25 can't split Chinese or Thai, and an English
    question shares no words with a Hindi passage, so fusing it in cut cross-lingual hits from ~88% to ~19%.
  * Detection needs no model: the share of letters in each script, then (for Latin script) how many words are
    the commonest function words of English and a few other languages.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np

from services import features

features.register("multilingual_docs", default=True)

MINILM = "minilm"
E5 = "multilingual-e5-small"

# Unicode script of a letter, by the first word of its character name.
_SCRIPTS = {
    "DEVANAGARI": "hi", "BENGALI": "bn", "GURMUKHI": "pa", "GUJARATI": "gu", "TAMIL": "ta", "TELUGU": "te",
    "KANNADA": "kn", "MALAYALAM": "ml", "ORIYA": "or", "ARABIC": "ar", "HEBREW": "he", "CYRILLIC": "ru",
    "GREEK": "el", "THAI": "th", "HANGUL": "ko", "HIRAGANA": "ja", "KATAKANA": "ja", "CJK": "zh", "GEORGIAN": "ka",
    "ARMENIAN": "hy", "ETHIOPIC": "am", "SINHALA": "si", "KHMER": "km", "LAO": "lo", "MYANMAR": "my",
}
# The commonest function words; a Latin-script text is the language whose words make up most of it.
_WORDS = {
    "en": "the of and to in is that for it with as was on are be by this from or an which not have has were at but",
    "es": "de la que el en y los del se las por un para con una su al lo como más pero sus le ya o este",
    "fr": "de la le et les des en du un une est que pour dans qui sur au par pas plus ne se ce sont avec",
    "de": "der die und in den von zu das mit sich des auf für ist im dem nicht ein eine als auch es an werden",
    "pt": "de que e o da do em para com não uma os no se na por mais as dos como mas ao ele das",
    "it": "di che e il la per un in del non una sono della le si con da gli al nel dei come anche",
    "nl": "de van het een en in is dat op te zijn voor met die niet aan er ook als bij door maar om",
    "id": "yang dan di dari ini itu dengan untuk tidak dalam akan pada juga ke karena ada atau oleh",
    "tr": "ve bir bu da de için ile olarak çok daha gibi olan en ama sonra kadar ne var her",
    "vi": "của và các có là trong được cho không những với một này người đã khi từ để",
    "ro": "și în care cu pe că din nu este mai sau pentru lui fost sunt al ale fi acest această dar și-a",
}
_SETS = {lang: set(words.split()) for lang, words in _WORDS.items()}
_TOKEN = re.compile(r"[^\W\d_]+", re.U)
NAMES = {"en": "English", "hi": "Hindi", "bn": "Bengali", "pa": "Punjabi", "gu": "Gujarati", "ta": "Tamil",
         "te": "Telugu", "kn": "Kannada", "ml": "Malayalam", "or": "Odia", "ar": "Arabic", "he": "Hebrew",
         "ru": "Russian", "el": "Greek", "th": "Thai", "ko": "Korean", "ja": "Japanese", "zh": "Chinese",
         "ka": "Georgian", "hy": "Armenian", "am": "Amharic", "si": "Sinhala", "km": "Khmer", "lo": "Lao",
         "my": "Burmese", "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese", "it": "Italian",
         "nl": "Dutch", "id": "Indonesian", "tr": "Turkish", "vi": "Vietnamese", "ro": "Romanian", "und": "another language"}


def _script(ch: str) -> str | None:
    try:
        first = unicodedata.name(ch).split(" ", 1)[0]
    except ValueError:
        return None
    return "latin" if first == "LATIN" else _SCRIPTS.get(first)


def detect(text: str, sample: int = 20000) -> str:
    """ISO 639-1 code of the text's main language ('en', 'hi', 'es', …), 'und' when it can't tell."""
    text = text[:sample]
    counts: dict[str, int] = {}
    for ch in text:
        if ch.isalpha():
            s = _script(ch)
            if s:
                counts[s] = counts.get(s, 0) + 1
    letters = sum(counts.values())
    if not letters:
        return "und"
    other = {k: v for k, v in counts.items() if k != "latin"}
    if other and sum(other.values()) / letters >= 0.3:
        # Japanese is written with kanji (CJK) alongside kana: any kana means Japanese
        if counts.get("ja"):
            return "ja"
        return max(other, key=other.get)
    words = [w.lower() for w in _TOKEN.findall(text)]
    if len(words) < 5:
        return "en"
    share = {lang: sum(w in s for w in words) / len(words) for lang, s in _SETS.items()}
    best = max(share, key=share.get)
    # English unless another language's function words clearly dominate (a list of names or numbers stays English)
    if best != "en" and share[best] >= 0.08 and share[best] > 1.5 * share["en"]:
        return best
    return "en"


def embedder_for_text(text: str) -> tuple[str, str]:
    """(embedder, language) for a new document's text."""
    lang = detect(text)
    if lang in ("en", "und") or not features.enabled("multilingual_docs"):
        return MINILM, lang
    return E5, lang


def embedder_of(meta: dict) -> str:
    return meta.get("embedder") or MINILM


def passage_vectors(texts: list[str], embedder: str) -> np.ndarray:
    from services.embeddings import get_model, get_multilingual

    if embedder == E5:
        return get_multilingual().encode_passages(texts)
    return get_model().encode(texts, show_progress_bar=False)


def query_vector(query: str, embedder: str) -> np.ndarray:
    from services.embeddings import get_model, get_multilingual

    if embedder == E5:
        return get_multilingual().encode_queries([query])
    return get_model().encode([query])


# ── How relevant is a passage of a multilingual document? ─────────────────────────────────────────────────────
# Neither reranker can say: the English cross-encoder cut Hindi recall@1 from 0.88 to 0.35, MultiBERT scored nearly
# everything 0.999, and e5's raw cosine drifts with the language (evals/multilingual/run.py, calibrate.py). What
# holds across languages is the *margin*: how far a passage stands above the document's other candidates (median for
# unanswerable questions 0.019-0.026 in all 7 languages, answerable 0.044-0.094; one threshold keeps 84% of
# answerable and drops 93% of unanswerable questions, vs 57% / 88% for raw cosine; evals/multilingual/relevance.py).
# A logistic fit maps it onto the reranker's 0..1 scale, so the same thresholds (0.2 nothing relevant, 0.35 try
# the web) and mixed-language pools work unchanged: a typical answer scores ~0.99, like the reranker's 0.994.
MARGIN_SLOPE, MARGIN_INTERCEPT = 137.3, -5.433
BASELINE_K = 19          # the margin is measured against the mean of the next 19 candidates


def relevance(cosines: list[float]) -> list[float]:
    """Reranker-scale scores (0..1) for one query's candidates from the same multilingual document."""
    if not cosines:
        return []
    order = sorted(cosines, reverse=True)
    rest = order[1:1 + BASELINE_K]
    if len(rest) < 3:
        return [0.5] * len(cosines)          # too few passages to tell: neutral, neither dropped nor favoured
    base = sum(rest) / len(rest)
    return [float(1 / (1 + np.exp(-(MARGIN_SLOPE * (c - base) + MARGIN_INTERCEPT)))) for c in cosines]
