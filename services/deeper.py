"""
A second try at a question the documents don't answer directly, before saying "I cannot find this".

The first answer refused, but search may still have found passages about the topic: the question just goes past what
they state ("What was the revenue a year earlier?" when only this year's revenue and the growth are given). Then the
answer may say what the passages do state, with citations, and reason across those facts under the labelled heading
(conversation.REASONING_HEADING), which the site shows apart from the facts and the self-check never treats as the
document's. General terms may be explained from general knowledge; facts about the document's own subject may not be
added. When the passages have nothing on the topic, the model replies NONE and the usual path goes on (the web).

Only refusals get here, so an answer that worked before is never changed.
"""

from __future__ import annotations

import logging
import re

from services import features
from services.conversation import REASONING_HEADING

features.register("second_look", default=True)

logger = logging.getLogger(__name__)

NONE = "NONE"

RULE = f"""A first look found no passage that states the answer directly. Look again: can the facts in the passages be
combined to answer it? For example, work out an earlier value from a current value and its growth rate, apply a stated
rule to the situation asked about, compare two things the passages describe, or explain a term the question uses (from general knowledge, in plain words)
and relate it to what the passages describe. Each of those is a useful answer. In particular, when the question asks
what a term means and the passages never define it, explaining the term and showing where it fits among the passages'
ideas IS the useful answer: give it, don't reply NONE. If yes, answer in two parts:
1. One sentence saying plainly that the document doesn't state this directly (no citation on that sentence), then one
   or two sentences with the facts you will use, each with its [n] citation.
2. A section that starts with the line **{REASONING_HEADING}** that reaches the answer from those facts: show any
   arithmetic in plain text (48.2 / 1.18 = 40.8, never LaTeX or $…$), and say in a few words how firm the conclusion is. Never add facts about the document's own subject
   (names, numbers, dates, events, decisions, people) that the passages don't contain, and don't guess at them.
This overrides the "cannot find" rule. If the facts can't be combined into a useful answer (the honest conclusion would
only be that it can't be known from them), reply with exactly {NONE} and nothing else."""


# Reasoning that concludes nothing ("it is impossible to determine …") is no answer: the usual path goes on instead.
_EMPTY = re.compile(r"\b(impossible to (determine|say|know|tell)|cannot (be )?(determine|determined|known|said|answered)|can'?t (be )?(determine|determined|known|tell)"
                    r"|(remains|is) unknown|(entirely |purely )?speculative|no (way|basis) to (determine|know|tell)|unsupported by the text"
                    r"|not (provided|available|given|stated) in the (supplied |provided )?(passages|text|document))\b", re.I)
# "The document doesn't state this directly [1][2][3]": numbers on a sentence about what isn't there point at nothing.
_NOT_STATED = re.compile(r"^([^.\n]*\b(does ?n[o']t|do not|doesn't) (state|say|specify|mention|give)[^.\n]*?)((?:\s*\[\d+\])+)", re.I)


def tidy(text: str) -> str | None:
    """The answer to show, or None when its reasoning reaches no conclusion."""
    head, _, reasoning = text.partition(REASONING_HEADING)
    first = re.split(r"(?<=[.!?])\s", reasoning.strip(" *\n"), maxsplit=1)[0]   # judged by how it opens
    if not reasoning.strip() or _EMPTY.search(first):
        logger.info("second look concluded nothing: %s", " ".join(reasoning.split())[:300])
        return None
    return _NOT_STATED.sub(r"\1", head.lstrip(), count=1) + REASONING_HEADING + reasoning


def worth_trying(chunks: list[dict]) -> bool:
    """Something was found at all (search returns the nearest passages even for nonsense; the model judges relevance)."""
    return bool(chunks)


def answer(question: str, chunks: list[dict], response_mode: str, turn, temperature: float = 0.3) -> str | None:
    """The reasoned answer (guarded, as streamed answers are), or None when the passages have nothing on it."""
    from services.injection import guard_output
    from services.llm import build_messages
    from services.llm_router import AllProvidersFailed, complete

    turn.deeper = True
    try:
        messages, _ = build_messages(question, chunks, response_mode, turn=turn)
        # the large model: this runs only after a refusal, and connecting facts is where size shows
        text, _ = complete("create", messages, temperature=temperature, max_tokens=1400)
    except AllProvidersFailed as e:
        logger.warning("second look failed: %s", e)
        return None
    finally:
        turn.deeper = False
    text = (text or "").strip()
    if not text or text.strip("*. ").upper() == NONE or REASONING_HEADING not in text:
        logger.info("second look: %s", (text or "")[:80])
        return None
    text = tidy(text)
    if text is None:
        return None
    report = guard_output(text, chunks)
    return None if report.get("leaked") else report["text"]
