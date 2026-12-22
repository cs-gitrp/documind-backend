"""
Conversation handling around the document pipeline: small talk, follow-ups and opinion questions.

The RAG and agent pipelines answer *document questions*. Real users also write "hi", "thanks",
"why?" or "which is best in your opinion?". This module decides what kind of turn it is:

* small talk ("hi", "thanks", "bye", "what can you do") -> a fixed, friendly reply that points back to
  the document. No retrieval, no LLM call, nothing to hallucinate.
* follow-up (any turn with earlier messages) -> one small LLM call rewrites it into a self-contained
  question ("why?" -> "Why is Progress Pulse the strongest idea?") so retrieval searches for the right
  thing, and the answer step sees the recent conversation.
* opinion ("your view", "which is best", "recommend") -> the answer may end with a clearly labelled
  reasoning section (REASONING_HEADING) built only from the cited facts. The self-check ignores that
  section, so it can't hide unsupported facts.

Benchmark safety: a first-turn document question (no history, no opinion phrasing) gets exactly the
same prompt as before. tests/test_conversation.py checks that for all 54 benchmark questions.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from services import features

logger = logging.getLogger(__name__)

REASONING_HEADING = "My reasoning (not stated in the document)"

# ── Small talk ───────────────────────────────────────────────────────────

_END = r"[\s!.?,:;)(\-~*^_]*(?:😊|🙂|👋|🙏|👍)?[\s!.?]*$"
_SMALLTALK: list[tuple[str, re.Pattern]] = [
    ("greeting", re.compile(r"^\s*(hi+|hii+|hey+|hello+|helo|hola|yo|namaste|good\s+(morning|afternoon|evening|day))(\s+(there|all|everyone|documind|bot))?" + _END, re.I)),
    # chatting rather than asking ("can you just talk to me?", seen by voice on 8 Dec): the same friendly steer
    ("greeting", re.compile(r"^\s*(how are you( doing)?( today)?|how'?s it going|what'?s up|sup|"
                            r"((can|could|will|would) you |please )?(just )?(talk|chat|speak) (to|with) me|"
                            r"can we (just )?(talk|chat)|let'?s (just )?(talk|chat))" + _END, re.I)),
    ("thanks", re.compile(r"^\s*(thanks?|thank\s*you|thx|ty|tysm|thanks a lot|thank you so much|much appreciated)(\s+(so much|a lot|again))?" + _END, re.I)),
    ("bye", re.compile(r"^\s*(bye+|goodbye|good\s*bye|see\s*(you|ya)|cya|take care|good\s*night|that'?s all|that is all)(\s+(for now|then))?" + _END, re.I)),
    ("ack", re.compile(r"^\s*(ok(ay)?|k+|cool|great|nice|awesome|perfect|got it|understood|alright|sure|fine|wow|good|makes sense)" + _END, re.I)),
    ("help", re.compile(r"^\s*(help|who are you|what are you|what can you do|what (to|can i|should i|do i) ask( you| here)?|how does this work|how do (i|you) use (this|you)|what do you do)" + _END, re.I)),
]
# T4: the same small talk in Hindi (Devanagari) and Hinglish. Matched after English.
_END_HI = r"[\s!.?,।:;)(\-~*^_]*(?:😊|🙂|👋|🙏|👍)?[\s!.?।]*$"
_SMALLTALK_HI: list[tuple[str, re.Pattern]] = [
    ("greeting", re.compile(r"^\s*(नमस्ते|नमस्कार|हेलो|हाय|namaskar|namaskaar|hello ji|hi ji)(\s+(जी|ji))?" + _END_HI, re.I)),
    ("thanks", re.compile(r"^\s*(धन्यवाद|शुक्रिया|थैंक ?यू|बहुत धन्यवाद|dhanyavaad|dhanyavad|dhanyawad|shukriya|thanku|thank you ji)(\s+(जी|ji))?" + _END_HI, re.I)),
    ("bye", re.compile(r"^\s*(अलविदा|बाय|फिर मिलेंगे|alvida|phir milenge|chalo bye|bye ji)" + _END_HI, re.I)),
    ("ack", re.compile(r"^\s*(ठीक है|अच्छा|समझ गया|समझ गई|theek hai|thik hai|accha|achha|samajh gaya|samajh gayi)" + _END_HI, re.I)),
    ("help", re.compile(r"^\s*(आप क्या कर सकते हैं|तुम कौन हो|आप कौन हैं|aap kya kar sakte ho|tum kaun ho|aap kaun ho)" + _END_HI, re.I)),
]


def smalltalk_kind(query: str) -> str | None:
    """'greeting' | 'thanks' | 'bye' | 'ack' | 'help', or None for anything else. Whole-message match only."""
    q = query.strip()
    if not q or len(q) > 60:
        return None
    for kind, pattern in (*_SMALLTALK, *_SMALLTALK_HI):
        if pattern.match(q):
            return kind
    # a filler word before it ("okay thanks", "oh great, thank you", "cool bye"): judge what follows
    rest = _LEAD.sub("", q, count=1)
    if rest != q and rest:
        return smalltalk_kind(rest)
    return None


_LEAD = re.compile(r"^\s*(ok(ay)?|oh|ah|alright|great|cool|nice|perfect|awesome|got it|sure|fine|good|accha|achha|theek hai)[\s,!.]+", re.I)


def _title(filename: str) -> str:
    return re.sub(r"\.(pdf|docx?|txt|md)$", "", filename or "this document", flags=re.I)


def smalltalk_reply(kind: str, filename: str, lang: str = "en") -> str:
    """A fixed reply that stays on topic: it acknowledges the message and offers help with the document."""
    name = f"**{_title(filename)}**"
    if lang == "hi":
        return {
            "greeting": f"नमस्ते! मैं {name} के बारे में आपकी मदद कर सकता हूँ। इसका सारांश, मुख्य तथ्य या किसी हिस्से के बारे में "
                        "कुछ भी पूछिए। हर जवाब उन हिस्सों का हवाला देता है जहाँ से वह आया है।",
            "thanks": f"आपका स्वागत है! क्या आप {name} के बारे में कुछ और जानना चाहेंगे?",
            "bye": "अलविदा! यह बातचीत History में सेव है, आप इसे बाद में फिर से शुरू कर सकते हैं।",
            "ack": f"अच्छा लगा कि यह काम आया। {name} के बारे में और जानना है? सारांश, मुख्य आँकड़े या किसी हिस्से के बारे में पूछिए।",
            "help": f"मैं {name} के बारे में सवालों के जवाब सिर्फ़ उसी के आधार पर देता हूँ और हर जवाब के साथ उसके हिस्सों का हवाला देता हूँ। "
                    "आप हिंदी या अंग्रेज़ी में, लिखकर या बोलकर पूछ सकते हैं।",
        }[kind]
    if lang == "hinglish":
        return {
            "greeting": f"Namaste! Main {name} ke baare mein aapki madad kar sakta hoon. Summary, key facts ya kisi section "
                        "ke baare mein kuch bhi poochiye. Har jawab apne source ka hawala deta hai.",
            "thanks": f"Aapka swagat hai! Kya aap {name} ke baare mein kuch aur jaanna chahenge?",
            "bye": "Alvida! Yeh baatcheet History mein save hai, aap ise baad mein phir se shuru kar sakte hain.",
            "ack": f"Accha laga ki yeh kaam aaya. {name} ke baare mein aur jaanna hai? Summary ya key numbers poochiye.",
            "help": f"Main {name} ke baare mein sawaalon ke jawab sirf usi ke aadhaar par deta hoon, aur har jawab ke saath "
                    "uske source dikhata hoon. Hindi ya English mein, likhkar ya bolkar poochiye.",
        }[kind]
    return {
        "greeting": f"Hi! I can help you with {name}. Ask me anything about it: a summary, the key facts, "
                    "or a specific section. Every answer cites the passages it comes from.",
        "thanks": f"You're welcome! Is there anything else you'd like to know about {name}?",
        "bye": "Goodbye! This conversation is saved in History, so you can pick it up later.",
        "ack": f"Glad that helps. Want to go further with {name}? You could ask for a summary, "
               "the key numbers, or what a particular section says.",
        "help": f"I answer questions about {name} using only what it says, and I cite the exact passages "
                "so you can check every answer. Try a summary, a specific fact, or a comparison. "
                "For multi-part questions, switch to Agent mode: it splits the question, searches for each "
                "part and checks every claim against the text.",
    }[kind]


def library_smalltalk_reply(kind: str, apps: list[str], lang: str = "en") -> str:
    """Small talk in a chat with no document chosen: no search runs; the reply says what DocuMind can answer from
    and how to point the chat at a document. (Other languages keep the general reply.)"""
    if lang != "en":
        return smalltalk_reply(kind, "your documents", lang)
    where = "your documents" + (f" and your connected apps ({', '.join(apps)})" if apps else "")
    pick = ("To focus on one document, pick it under **Recent documents** or **From library**; to add one, "
            "use **Upload**, **Link** or **Drive**.")
    return {
        "greeting": f"Hi! Ask me anything and I'll answer from {where}, citing where each part comes from. {pick}",
        "thanks": f"You're welcome! Anything else you'd like to find in {where}?",
        "bye": "Goodbye! This conversation is saved in History, so you can pick it up later.",
        "ack": f"Glad that helps. Ask another question about {where}, or {pick[0].lower()}{pick[1:]}",
        "help": f"I answer from {where} and cite the exact passages, so you can check every answer. When they don't "
                f"cover a question, I can look it up on the web and label that part clearly. {pick}",
    }[kind]


# ── Opinion questions ────────────────────────────────────────────────────

# Explicit requests for a judgement. Plain "why …" is NOT here: "Why might risk metrics differ…?" is a
# document question, and benchmark questions must keep their prompt.
_OPINION = re.compile(
    r"\b(your (own )?(opinion|view|take|thoughts?|reasoning|judg(e)?ment|recommendation|pick|choice)"
    r"|in your (opinion|view)|(do|would) you (think|recommend|suggest|choose|pick|prefer)"
    r"|what do you (think|recommend|suggest)|according to you|you think"
    r"|(which|what) (one |idea |option )?(is|are|would be|seems) (the )?(best|strongest|most promising|weakest|worst)"
    r"|(the )?best (idea|option|choice|approach)|should (i|we) (choose|pick|go with|prioriti[sz]e|start with)"
    r"|pros and cons|is it (a )?(good|bad|worth)|worth it|recommend)\b",
    re.I,
)


def wants_reasoning(query: str) -> bool:
    return bool(_OPINION.search(query))


# A passage the user quotes ("Explain this part: “...”", the extension's selection actions). Unclosed counts too: a
# selection cut at 400 letters ends in "…”" or nothing.
QUOTED = re.compile(r'“[^”]*(?:”|$)|„[^“”]*(?:[“”]|$)|«[^»]*(?:»|$)|"[^"]*"')   # a lone " may be inches
QUOTE_WORDS = 6


def quotes_a_passage(query: str) -> bool:
    """True when the message quotes a passage: it says what it's about, so it needs no follow-up rewrite."""
    return any(len(m.group(0).split()) >= QUOTE_WORDS for m in QUOTED.finditer(query))


# How-to-answer phrases that only add noise to a search ("based on your reasoning, not the docs, …").
_META = re.compile(
    r"\b(based on|using|with|from) your (own )?(reasoning|opinion|judg(e)?ment|view|knowledge)\b"
    r"|\b(and |but )?not (from |based on |using )?(the )?(docs?|documents?|pdf|file|text)\b"
    r"|\bin your (own )?(opinion|view)\b|\baccording to you\b|\b(please|kindly|just|tell me)\b",
    re.I,
)


def search_text(question: str) -> str:
    """The question without how-to-answer phrases, for retrieval. Unchanged if little would be left."""
    cleaned = _META.sub(" ", question)
    cleaned = re.sub(r"(\s*[,;:]\s*)+", ", ", cleaned)          # collapse leftover ", , "
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"^[\s,;:.\-]+|[\s,;:\-]+(?=[?.!]?$)", "", cleaned).strip()
    cleaned = re.sub(r"\s+([,?.!])", r"\1", cleaned)
    if len(cleaned.split()) < 3:
        return question
    return cleaned[0].upper() + cleaned[1:]


# ── Follow-ups ───────────────────────────────────────────────────────────

CONDENSE_PROMPT = """Rewrite the user's latest message as one self-contained question about the document, using the
conversation to resolve what it refers to ("why?", "the second one", "explain that"). Keep the user's
intent; don't answer it. The question is used to search the document, so drop instructions about how to
answer ("based on your reasoning", "not from the docs", "in your opinion") and keep only what is asked
about. If it is already self-contained, return it unchanged.

Conversation:
{history}

Latest message: {question}

Return ONLY JSON: {{"question": "...", "asks_for_opinion": true or false}}
asks_for_opinion is true when the user wants your judgement, reasoning or recommendation (for example
"why do you say that", "which is best", "based on your reasoning"), false for a plain fact question."""

_CITE = re.compile(r"\s?\[\d+\]")
_MARKER = re.compile(r"⟦[^⟧]*⟧")
HISTORY_TURNS = 6         # messages (3 exchanges)
HISTORY_CHARS = 1200      # per message in the prompt


def clean_history(history: list[dict]) -> list[dict]:
    """Recent turns for a prompt: citation numbers removed (they pointed at old passages), length capped."""
    out = []
    for m in history[-HISTORY_TURNS:]:
        if m.get("role") not in ("user", "assistant") or not m.get("content"):
            continue
        text = _MARKER.sub("", _CITE.sub("", m["content"])).strip()
        if len(text) > HISTORY_CHARS:
            text = text[:HISTORY_CHARS].rsplit(" ", 1)[0] + " …"
        out.append({"role": m["role"], "content": text})
    return out


def _history_text(history: list[dict]) -> str:
    return "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history)


@dataclass
class Turn:
    question: str            # the self-contained question the answer step sees (user's wording kept)
    original: str            # what the user typed
    reasoning: bool          # the answer may add a labelled reasoning section
    history: list[dict]      # cleaned recent turns for the answer prompt ([] on a first turn)
    smalltalk: str | None = None
    search: str = ""         # what to retrieve with: the question minus how-to-answer phrases
    spoken: bool = False     # asked by voice: the answer is read aloud (T1), so it's short and plain
    language: str = "en"     # T4: 'en' | 'hi' | 'hinglish'; non-English answers in that language, search in English
    visual: bool = False     # C2 auto mode routed a visual request: lay the answer out as a table or steps
    level: str = "standard"  # U2 reading level: simple | standard | expert (standard adds no rule)
    deeper: bool = False     # a second look after a refusal (services/deeper.py)

    def __post_init__(self) -> None:
        if not self.search:
            self.search = search_text(self.question) if self.reasoning else self.question


def prepare_turn(query: str, history: list[dict] | None, language: str | None = None) -> Turn:
    """
    Classify the turn; for follow-ups, make the question self-contained (one small LLM call).
    `language` comes from speech-to-text for voice questions; typed ones are detected from the text.
    """
    from services import language as lang_svc

    lang = lang_svc.normalise(language) if language else lang_svc.detect(query)
    kind = smalltalk_kind(query)
    hist = clean_history(history or [])
    if kind:
        return Turn(query, query, False, hist, smalltalk=kind, language=lang)
    turn = _prepare(query, hist)
    if lang != "en":
        # Documents are English: search with an English version, answer in the user's language (T4).
        english = lang_svc.to_english(turn.question)
        turn.search = search_text(english) if turn.reasoning else english
        turn.reasoning = turn.reasoning or wants_reasoning(english)
        turn.language = lang
    return turn


def _prepare(query: str, hist: list[dict]) -> Turn:
    reasoning = wants_reasoning(query)
    if not hist or quotes_a_passage(query):
        # A quoted passage is its own subject: the rewrite reduced "Explain this part: “<three sentences>”" to
        # "What does the passage mean?", and search found the reference list (12 Dec 2026).
        # The answer step keeps "in your opinion": without it, "Which risk is the most serious?" reads as a
        # fact question the document doesn't answer, and the model refuses. Only retrieval drops it.
        return Turn(query, query, reasoning, hist)

    from services.claim_check import parse_json_object
    from services.llm_router import AllProvidersFailed, complete

    question = query
    try:
        raw, _ = complete(
            "rewrite",
            [{"role": "user", "content": CONDENSE_PROMPT.format(history=_history_text(hist), question=query)}],
            temperature=0.0,
            max_tokens=400,
        )
        parsed = parse_json_object(raw) or {}
        q = parsed.get("question")
        if isinstance(q, str) and 3 <= len(q.strip()) <= 400:
            question = q.strip()
        reasoning = reasoning or parsed.get("asks_for_opinion") is True or wants_reasoning(question)
    except AllProvidersFailed as e:
        logger.warning("follow-up rewrite failed, using the message as-is: %s", e)
    return Turn(question, query, reasoning, hist)


# ── Prompt pieces ────────────────────────────────────────────────────────

FOLLOWUP_RULE = """This continues a conversation (earlier turns are above). Use them to understand what the question
refers to, but take every fact from the passages below, not from earlier answers."""

QUOTE_RULE = """The user quoted text from the document. Find it in the passages and do what they ask with it (explain it,
simplify it, summarise it, say what it means), using those passages and citing them. That counts as found: reply
"I cannot find this information" only if the quoted text is in none of the passages."""

PARTS_RULE = """The question asks more than one thing. Take each part on its own: answer every part the passages cover, with its
citations, then say in one short sentence which part the document doesn't say. This overrides the "cannot find" rule: reply
"I cannot find this information in the provided document." on its own only if the passages cover none of the parts."""

REASONING_RULE = f"""The user is asking for your judgement. First state the relevant facts from the passages, with citations.
Then add a short section that starts with the line **{REASONING_HEADING}** and answer the question
directly there, weighing those facts. In that section, don't introduce facts, numbers or names that the
passages don't contain. End the answer with that section. The document usually won't state an opinion,
ranking or recommendation itself; that is expected and is not a reason to refuse. This overrides the
"cannot find" rule: use that reply only if the passages say nothing at all about the topic asked about."""


# U2 reading levels. "standard" has no rule, so the benchmark's prompts are unchanged.
features.register("reading_level", default=True)
LEVEL_RULES = {
    "simple": """Write for a reader new to this topic: short sentences, everyday words, one idea per sentence. When
you must use a technical term from the passages, explain it in plain words the first time. Simpler wording
never means fewer facts or citations: keep every [n] citation and don't add anything the passages don't say.""",
    "expert": """Write for an expert reader: precise and compact. Use the document's own technical terms without
explaining them, and give exact figures, conditions and section or table references where the passages
have them. Keep every [n] citation.""",
}


SPOKEN_RULE = """The user asked by voice and will hear the answer read aloud. Answer in 2-4 short, plain sentences
(about 60 words), the way you would say it out loud: no tables, headings, bullet lists or bold, and write
symbols as words ("percent", not "%"). Keep the [n] citations right after the sentences they support; they
are shown on screen, not read out."""


def extra_rules(turn: Turn | None) -> str:
    """Rules added to the answer prompt for follow-ups, opinion, voice and visual questions; '' for a plain typed first turn."""
    from services.coverage import split_parts

    if turn is None:
        return ""
    parts = []
    if turn.history:
        parts.append(FOLLOWUP_RULE)
    if turn.deeper:
        pass
    elif quotes_a_passage(turn.original):
        # "Explain this part: <passage>" as a follow-up got "I cannot find this information" 3 times in 5, with the
        # passage first in the context: an explanation isn't literally in the document (12 Dec 2026)
        parts.append(QUOTE_RULE)
    elif len(split_parts(turn.question)) > 1:
        # "What was the revenue, and who is the CEO?" was refused whole 7 times in 8, with the revenue in the first
        # passage, because one half wasn't there (19 Dec 2026)
        parts.append(PARTS_RULE)
    if turn.deeper:
        from services.deeper import RULE as DEEPER_RULE

        parts.append(DEEPER_RULE)
    elif turn.reasoning:
        parts.append(REASONING_RULE)
    if turn.spoken:
        parts.append(SPOKEN_RULE)
    if turn.visual:
        from services.routing import VISUAL_RULE

        parts.append(VISUAL_RULE)
    if turn.level in LEVEL_RULES:
        parts.append(LEVEL_RULES[turn.level])
    if turn.language != "en":
        from services.language import rule

        parts.append(rule(turn.language))
    return "\n".join(parts)


def split_reasoning(answer: str) -> tuple[str, str]:
    """(facts, reasoning): the self-check verifies only the facts part."""
    i = answer.find(REASONING_HEADING)
    if i < 0:
        return answer, ""
    start = answer.rfind("\n", 0, i)
    start = 0 if start < 0 else start
    return answer[:start].rstrip(), answer[start:].strip()
