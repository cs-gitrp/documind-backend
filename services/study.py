"""
U3 Study mode (PRD U3, TRD §6 U3): a quiz and flashcards made from the document.

Generated through services/structured.py from passages spread over the whole document: every question and
card cites its passages; the claim checked for a question is the question with its correct answer and the
explanation, so a quiz never teaches something the document doesn't say. Unsupported items are dropped
(target: >= 95% of answers verified). The web app shows the explanation and the passage after each answer.
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from services import artifacts, features, jobs, structured
from services.structured import Cited

logger = logging.getLogger(__name__)
features.register("study", default=True)

VERSION = "1"
PASSAGES = 24             # spread over the document: one generation call
MAX_QUESTIONS = 8
MAX_CARDS = 12


class QuizQuestion(Cited):
    question: str = Field(description="one clear question about something the passages state")
    options: list[str] = Field(description="exactly 4 short answer options; one is correct, the others plausible but wrong")
    answer: int = Field(description="index (0-3) of the correct option")
    explanation: str = Field(description="one or two sentences, from the passages, saying why the answer is right")

    def claim(self) -> str:
        right = self.options[self.answer] if 0 <= self.answer < len(self.options) else ""
        return f"{self.question} Answer: {right}. {self.explanation}"


class Flashcard(Cited):
    front: str = Field(description="a term, name or short question")
    back: str = Field(description="its definition or answer from the passages, one or two sentences")

    def claim(self) -> str:
        return f"{self.front}: {self.back}"


class StudySet(BaseModel):
    questions: list[QuizQuestion] = Field(description=f"{MAX_QUESTIONS} multiple-choice questions on the main points, "
                                                      "spread over the passages")
    cards: list[Flashcard] = Field(description=f"up to {MAX_CARDS} flashcards for the key terms, names and facts")


TASK = """Make study material from these passages for someone learning this document.
- questions: test understanding of the main points, not trivia like page numbers. Each has exactly 4 options:
  the correct one and three plausible wrong ones of the same kind (wrong numbers, other terms from the
  document, reversed statements). Vary which position holds the correct answer.
- cards: the key terms, names and facts, front and back.
Use only what the passages state."""


def _valid(q: QuizQuestion) -> bool:
    opts = [o.strip() for o in q.options]
    return len(opts) == 4 and len({o.lower() for o in opts}) == 4 and all(opts) and 0 <= q.answer < 4 and bool(q.explanation.strip())


def build(doc_id: str, report: jobs.Report) -> jobs.BuildOutput:
    import config
    from services.brief import _spread, load_chunks

    chunks = load_chunks(doc_id, config.INDEX_DIR)
    if not chunks:
        raise jobs.UserFacingError("This document has no text to study.")
    passages = _spread(chunks, PASSAGES)
    report("Writing questions and flashcards", 20)
    try:
        r = structured.generate(StudySet, TASK, passages, role="answer", max_tokens=5000)
    except structured.StructuredError as e:
        raise jobs.UserFacingError(f"Could not make study material right now ({e}). Try again later.") from e
    if not r.verified:
        # The quiz promises its answers come from the document: unchecked material isn't shown.
        raise jobs.UserFacingError("Could not check the study material against the document right now. Try again later.")
    data: StudySet = r.data  # type: ignore[assignment]

    def cites(item: Cited) -> list[dict]:
        return [{"chunk_id": passages[c - 1]["chunk_id"], "page": passages[c - 1]["page"]} for c in item.cites if 1 <= c <= len(passages)]

    questions = [q for q in data.questions if _valid(q)][:MAX_QUESTIONS]
    cards = [c for c in data.cards if c.front.strip() and c.back.strip()][:MAX_CARDS]
    payload = {
        "questions": [{"question": q.question.strip(), "options": [o.strip() for o in q.options], "answer": q.answer,
                       "explanation": q.explanation.strip(), "cites": cites(q), "support": q.support} for q in questions],
        "cards": [{"front": c.front.strip(), "back": c.back.strip(), "cites": cites(c), "support": c.support} for c in cards],
        "stats": {"passages": len(passages), "of": len(chunks), "dropped_uncited": r.dropped_uncited,
                  "dropped_unsupported": r.dropped_unsupported, "dropped_malformed": len(data.questions) - len(questions)},
    }
    if not payload["questions"] and not payload["cards"]:
        raise jobs.UserFacingError("No study material could be checked against this document.")
    return jobs.BuildOutput(payload=payload, models=r.models)


@artifacts.register("study", version=VERSION, feature="study", est_tokens=15000)
def build_study(doc, params, report):
    return build(doc.id, report)
