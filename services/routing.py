"""
C2 Auto mode (PRD C2, TRD §6 C2): DocuMind picks how to answer, and says why.

  smalltalk   -> the fixed on-topic reply (no LLM)
  fact        -> fast answer (hybrid retrieval + rerank, one LLM call)
  opinion     -> fast answer with the labelled "My reasoning" section
  multi_part  -> research agent (plans sub-questions, self-checks claims)
  summary     -> the document's brief (S1) when it's ready and the whole document is asked about;
                 otherwise a detailed fast answer
  visual      -> a visual answer (S4): a cited flowchart, timeline or table, drawn by the web app

The intent comes from M1 (services/intent.py), or its rules fallback. The decision travels to the web
app in a ⟦route …⟧ marker and is stored on the answer, so the chip survives a reload; the user can
always re-ask in the other mode.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from services import features
from services import intent as intent_svc

features.register("auto_mode", default=True)

REASONS = {
    "smalltalk": "Small talk: a quick reply, no search needed",
    "fact": "Fast answer: a single, direct question",
    "opinion": "Fast answer with reasoning: you asked for a judgement, so facts come first, then a labelled opinion",
    "multi_part": "Agent: your question has several parts, so each is researched and checked",
    "summary_brief": "Summary: from the document's brief, already checked against the text",
    "summary": "Detailed answer: a summary of that part of the document",
    "visual": "Visual answer: drawn as a diagram, flowchart, timeline, chart or table from the cited passages",
}
VISUAL_RULE = """The user asked for a visual (a chart, diagram, table, timeline or flow). Present the answer in the
most visual form text allows: a Markdown table for comparisons and lists of attributes, a numbered list of
steps for processes and flows, a dated list for timelines. Put each [n] citation inside the cell or step
that states the fact, and don't add a separate "Sources" line."""

# "Put the three risks in a table" searches for "the three risks": layout words only add noise to retrieval
# (measured: the right passage reranked 0.02 with them).
_VISUAL_ASK = re.compile(
    r"\b(please |pls |can you |could you )?(put|show|make|draw|create|give( me)?|build|sketch|map out|lay out|"
    r"present|display|visuali[sz]e|chart|tabulate|plot)\b|\b(as|in|into|with|using)?\s*(an? |the )?"
    r"(table|chart|bar chart|graph|(visual |arrow |block |architecture |system |layered |structure )*diagram|flow ?chart|"
    r"flow diagram|timeline|mind ?map|visual|tree|org chart)s?\b"
    r"|\b(of|for)\b(?=\s*$)",
    re.I,
)


def search_text_for_visual(question: str) -> str:
    """The question minus "make a table of" / "as a flowchart"; unchanged if too little would be left."""
    cleaned = re.sub(r"\s{2,}", " ", _VISUAL_ASK.sub(" ", question)).strip(" ,.;:?!-")
    cleaned = re.sub(r"^(of|for|about|showing)\s+", "", cleaned, flags=re.I)
    return cleaned if len(cleaned.split()) >= 2 else question

_SUMMARY_WORDS = re.compile(
    r"\b(summar\w*|overview|tl;?dr|gist|key|main|points?|takeaways?|ideas?|brief|recap|nutshell|quick|short|"
    r"give|me|please|pls|can|could|you|a|an|the|this|that|whole|entire|full|document|doc|pdf|file|report|paper|"
    r"of|in|on|from|for|about|what|is|it|its|explain|tell|to|like|i'?m|10|five|5|bullet|bullets|paragraph|one|lines?|"
    r"sentences?|few|words?|simple|terms|saransh|sankshep|do|dijiye|batao|bata|is|ka|ki|ke|kya|hai|"
    r"सारांश|संक्षेप|मुख्य|बातें|इस|का|की|दीजिए|बताइए|बताओ|दो|दस्तावेज़|में|क्या|है)\b",
    re.I,
)


@dataclass
class Route:
    route: str          # rag | agent | brief | smalltalk
    intent: str
    reason: str
    confidence: float
    source: str         # model | rules
    ms: float

    def marker(self) -> str:
        return f"\n⟦route {json.dumps(asdict(self))}⟧\n"

    def to_json(self) -> str:
        return json.dumps(asdict(self))


_DOC_NOUNS = re.compile(
    r"\b(contract|agreement|lease|policy|handbook|manual|guide|book|novel|story|plot|article|study|framework|"
    r"publication|filing|statement|proposal|thesis|chapters?|everything|it'?s|whats?|गाइड|रिपोर्ट|किताब)\b", re.I)
_PART = re.compile(r"\b(chapter|section|part|page|clause|appendix|table|figure|अध्याय|भाग|खंड)\s*\w*\d|\b(chapter|section|clause)\b", re.I)


def whole_document(text: str) -> bool:
    """'Summarise this document' (whole) vs 'summarise section 3' or 'the part about fees' (a part): nothing
    left after removing summary vocabulary and document nouns means the whole document."""
    if _PART.search(text):
        return False
    rest = _DOC_NOUNS.sub(" ", _SUMMARY_WORDS.sub(" ", text))
    return not re.findall(r"[^\W\d_]{3,}", rest)


# A summary asked for in so many words: whole_document() alone also passes "What is it?"
_SUMMARY_ASK = re.compile(r"\b(summar\w*|overview|tl;?dr|gist|recap|nutshell|takeaways?|(key|main) (points?|ideas|facts)|saransh|sankshep)\b",
                          re.I)


def whole_summary(text: str) -> bool:
    """'Give me the main points', 'Summarise this': the whole document, with nothing in it to search for."""
    return bool(_SUMMARY_ASK.search(text)) and whole_document(text)


# "Main points of that", "summarise what you said": about the last answer, not the document
_POINTS_BACK = re.compile(r"\b(that|those|above|previous|earlier|last answer|you (just )?(said|wrote|told|mentioned)|your (last )?(answer|reply))\b",
                          re.I)


def whole_summary_turn(question: str, typed: str) -> bool:
    """A summary of the whole document, judged on the rewritten question or on what the user typed. A follow-up's rewrite
    adds the document's name ("What are the main points of the NIST AI RMF?"), which reads as a narrower ask; the typed
    words still say "the main points", unless they point back at the conversation."""
    return whole_summary(question) or (whole_summary(typed) and not _POINTS_BACK.search(typed))


def decide(query: str, turn, brief_ready: bool) -> Route:
    """`turn` is the prepared turn (services/conversation.py): follow-ups are routed on the rewritten question."""
    if turn.smalltalk:
        return Route("smalltalk", "smalltalk", REASONS["smalltalk"], 1.0, "rules", 0.0)
    got = intent_svc.classify(turn.question if turn.history else query)
    label = got.label
    if label == "smalltalk":
        # The canned reply needs the precise small-talk patterns to agree (they didn't: turn.smalltalk is
        # None). A question taken for small talk gets no answer at all; small talk taken for a question
        # gets a short "not in the document" reply. Measured 4 Dec 2026: the model alone sent 17 of 76
        # test fact questions ("why?", "Who is the landlord?") to small talk.
        label, route, reason = "fact", "rag", REASONS["fact"]
    elif label == "multi_part":
        route, reason = "agent", REASONS["multi_part"]
    elif label == "summary" and brief_ready and turn.language == "en" and whole_document(turn.question):
        route, reason = "brief", REASONS["summary_brief"]
    else:
        route, reason = "rag", REASONS.get(label, REASONS["fact"])
    return Route(route, label, reason, round(got.confidence, 3), got.source, got.ms)


def brief_answer(payload: dict, doc_id: str, index_dir: str) -> tuple[str, list[dict]] | None:
    """The brief's summary as a cited answer: [n] numbers point at the passages each sentence cites."""
    sentences = [s for s in payload.get("summary") or [] if s.get("text")]
    if not sentences:
        return None
    meta_path = Path(index_dir) / f"{doc_id}_meta.json"
    chunks = json.loads(meta_path.read_text(encoding="utf-8")).get("chunks", []) if meta_path.exists() else []
    order: dict[int, int] = {}
    sources: list[dict] = []
    lines = []
    for s in sentences:
        marks = []
        for c in s.get("cites") or []:
            cid = c.get("chunk_id")
            if cid is None:
                continue
            if cid not in order:
                order[cid] = len(order) + 1
                text = chunks[cid] if 0 <= cid < len(chunks) else ""
                sources.append({"chunk_id": cid, "page": c.get("page"), "score": None, "rrf_score": None,
                                "rerank_score": None, "text": text[:300], "origin": "brief"})
            marks.append(f"[{order[cid]}]")
        lines.append(s["text"].strip() + (" " + "".join(dict.fromkeys(marks)) if marks else ""))
    title = payload.get("title") or "this document"
    return f"**{title}**\n\n" + " ".join(lines), sources
