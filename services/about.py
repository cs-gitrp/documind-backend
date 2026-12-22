"""
Questions about DocuMind itself ("who built you?", "are you an AI?", "what is DocuMind?").

They aren't about anyone's documents, so searching those found nothing and the answer was "I cannot find this
information in your documents" (live, 22 Dec 2026). They are answered from a fixed sheet of facts instead:
services/data/about/identity.md (who is answering, who made it) and site.md (a copy of the website's
public/about-documind.txt, kept in step with it). The model may only use that sheet; nothing in it is a document's.

`asks_about` is strict: only questions put to the assistant itself, or naming DocuMind. "Who is Chandan?" alone isn't
here: a library may hold someone else called Chandan; it is answered from the sheet only when the documents had
nothing (`mentions_maker`).
"""

from __future__ import annotations

import logging
import re
from functools import cache
from pathlib import Path

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent / "data" / "about"

_YOU = r"(you|u|yourself|this (app|tool|site|website|assistant|bot|thing)|documind|docu mind)"
_ABOUT = re.compile(
    r"^\s*(?:(?:hey|hi|ok|so|and|but|tell me|please|pls),?\s+)*"
    rf"(?:who|what|which|whom)\s+(?:company\s+|person\s+|team\s+)?(?:built|made|created|developed|designed|coded|programmed|owns|trained|runs|is behind|are behind)\s+{_YOU}"
    rf"|^\s*who\s+(?:is|'s|are)\s+(?:your|the)\s+(?:creator|developer|maker|author|owner|founder|builder)s?(?:\s+of\s+{_YOU})?"
    rf"|^\s*(?:are|r)\s+(?:you|u)\s+(?:an?\s+)?(?:ai|a\.i\.|bot|robot|human|person|real|machine|llm|chat\s*gpt|gpt|chatbot|language model)"
    rf"|^\s*(?:is\s+this|is\s+documind)\s+(?:an?\s+)?(?:ai|bot|human|person|real|chat\s*gpt|free|open source|safe|private)"
    rf"|^\s*what\s+(?:is|'s)\s+(?:documind|docu mind|this (?:app|tool|site|website))"
    rf"|^\s*(?:who|what)\s+(?:are|r)\s+(?:you|u)\b"
    rf"|^\s*tell\s+me\s+about\s+(?:yourself|documind|this (?:app|tool|site))"
    rf"|^\s*(?:what|which)\s+(?:ai\s+|language\s+)?(?:model|llm|ai)s?\s+(?:are you|do you use|powers?|runs?|is behind)"
    rf"|^\s*how\s+(?:do|does)\s+(?:you|documind)\s+work"
    r"|\b(?:who\s+is|about)\s+chandan\s+singh\b",
    re.I,
)
_MAKER = re.compile(r"\bchandan\b|\bdocumind\b", re.I)


def asks_about(query: str) -> bool:
    """A question put to DocuMind about itself, answered before any search."""
    q = query.strip()
    return 0 < len(q) <= 140 and bool(_ABOUT.search(q))


def mentions_maker(query: str) -> bool:
    """Names DocuMind or its maker: worth the sheet when the documents had nothing on it."""
    return bool(_MAKER.search(query))


@cache
def sheet() -> str:
    return "\n\n".join((HERE / f).read_text(encoding="utf-8").strip() for f in ("identity.md", "site.md"))


RULES = """You are DocuMind's assistant answering a question about DocuMind itself, in the first person ("I").
Use only the facts sheet below. Don't add facts it doesn't contain (no dates, numbers, people or features beyond it). If
the sheet doesn't say, say you don't know that. Be warm and brief: 1-4 sentences, plain words, no headings. Don't
mention "the sheet". Links may be given as written in it."""

FALLBACK = ("I'm DocuMind, an AI assistant that answers from the documents you give it and shows where each answer "
            "came from. Chandan Singh designed and built it.")


def reply(question: str, extra_rules: str = "") -> str:
    from services.llm_router import AllProvidersFailed, complete

    rules = RULES + (f"\n{extra_rules}" if extra_rules else "")
    messages = [{"role": "system", "content": f"{rules}\n\nFACTS SHEET\n{sheet()}"}, {"role": "user", "content": question}]
    try:
        text, _ = complete("answer", messages, temperature=0.2, max_tokens=400)
    except AllProvidersFailed as e:
        logger.warning("about reply failed: %s", e)
        return FALLBACK
    return text or FALLBACK
