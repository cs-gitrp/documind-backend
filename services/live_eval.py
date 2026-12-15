"""
R4 live evaluation (PRD R4, TRD §6 R4): every night a sample of the previous day's real answers is judged for
groundedness, and only the numbers are kept and published.

Deviation from the TRD's first design (a GitHub Action reading traces from Langfuse and judging them on the
runner): the Action only triggers the run. Sampling and judging happen here, on the server, from the answers
already in the database, so no user question, answer or passage ever leaves the server or reaches a CI log.

Per answer, the benchmark's judge (evals/benchmark/answers.py) without its reference answer: the pinned "judge"
model splits the answer into claims, and labels each against the passages the answer was given; a "yes" or
"partial" must quote the passages, or it becomes "no" (services/claim_check.verify_claims, as in production).
Scores also go to the answer's Langfuse trace, next to the user's thumbs.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import random
import statistics

from models.database import ChatSession, LiveScore, Message, SessionLocal

logger = logging.getLogger(__name__)

SAMPLE = int(os.getenv("LIVE_EVAL_SAMPLE", "20"))
MODES = ("rag", "agent")                 # answers written from passages (small talk, briefs and web answers aside)
SCORE = {"yes": 1.0, "partial": 0.5, "no": 0.0}

PROMPT = """You are a strict evaluator of answers produced by a document question-answering system.
Be skeptical: the system often adds plausible details that the passages do not contain.

QUESTION:
{question}

RETRIEVED PASSAGES (the only material the system was allowed to use):
{passages}

SYSTEM ANSWER:
{answer}

1. Split the SYSTEM ANSWER into its distinct factual claims (ignore filler such as "Here is a summary").
   For each claim give:
   - "text": the claim
   - "cited": passage numbers it cites (from [n] or 【n】 markers; [] if none)
   - "supported": "yes" only if the passages state EVERYTHING in the claim (paraphrase is fine); "partial" if
     the core is in the passages but the claim adds details the passages do not state; "no" otherwise
   - "evidence": for "yes"/"partial", a VERBATIM quote (5-30 words) copied from the passages; "" for "no"
   - "citation_ok": true/false whether a CITED passage contains that support; null if nothing is cited
2. "abstained": true if the system said it cannot find / the document does not contain the answer, else false.

Return ONLY JSON:
{{"claims": [{{"text": "...", "cited": [1], "supported": "yes", "evidence": "...", "citation_ok": true}}], "abstained": false}}"""


def _passages(doc_id: str, sources: list[dict]) -> list[str]:
    """The full text of the passages the answer was given, in its citation order ([1] = the first source)."""
    from services.sources import _meta

    try:
        chunks = _meta(doc_id)["chunks"]
    except FileNotFoundError:
        return []                                    # the document was deleted: can't judge this answer
    out = []
    for s in sources:
        cid = s.get("chunk_id")
        out.append(chunks[cid] if isinstance(cid, int) and 0 <= cid < len(chunks) else s.get("text", ""))
    return out


def _candidates(db, day: datetime.date) -> list[tuple[Message, str, str]]:
    """(answer, question, document id) for the day's passage-grounded answers not judged yet."""
    start = datetime.datetime.combine(day, datetime.time(), tzinfo=datetime.timezone.utc).replace(tzinfo=None)
    end = start + datetime.timedelta(days=1)
    done = {m for (m,) in db.query(LiveScore.message_id).filter(LiveScore.day == day.isoformat())}
    rows = (db.query(Message, ChatSession.document_id)
            .join(ChatSession, ChatSession.id == Message.session_id)
            .filter(Message.role == "assistant", Message.mode.in_(MODES), Message.created_at >= start,
                    Message.created_at < end, ChatSession.document_id.isnot(None))
            .all())
    out = []
    for msg, doc_id in rows:
        if msg.id in done or not msg.sources or msg.sources == "[]":
            continue
        question = (db.query(Message.content)
                    .filter(Message.session_id == msg.session_id, Message.role == "user",
                            Message.created_at <= msg.created_at)
                    .order_by(Message.created_at.desc()).limit(1).scalar()) or ""
        out.append((msg, question, doc_id))
    return out


def yesterday() -> datetime.date:
    return datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(days=1)


def planned(day: datetime.date, sample: int = SAMPLE) -> int:
    """How many answers a run for `day` will judge (the rest of the day's sample not judged yet)."""
    db = SessionLocal()
    try:
        return min(len(_candidates(db, day)), sample)
    finally:
        db.close()


def judge(question: str, answer: str, passages: list[str]) -> tuple[dict, str] | None:
    """The judge's scores for one answer, and the model that gave them; None if the judge is unavailable."""
    from services.claim_check import parse_json_object, verify_claims
    from services.llm_router import AllProvidersFailed, complete

    numbered = "\n\n".join(f"[{i + 1}]: {p}" for i, p in enumerate(passages))
    prompt = PROMPT.format(question=question, passages=numbered, answer=answer or "(empty answer)")
    verdict, model = None, ""
    for budget in (3000, 6000):                       # reasoning tokens count against max_tokens
        try:
            raw, used = complete("judge", [{"role": "system", "content": "You are a strict evaluator. Output only valid JSON."},
                                           {"role": "user", "content": prompt}], temperature=0.0, max_tokens=budget)
        except AllProvidersFailed:
            return None
        verdict = parse_json_object(raw)
        model = f"{used.provider}:{used.model}" if used else ""
        if verdict and isinstance(verdict.get("claims"), list):
            break
        verdict = None
    if verdict is None:
        return None
    claims = verify_claims([c for c in verdict["claims"] if isinstance(c, dict)], "\n\n".join(passages))
    claims = [c for c in claims if c.get("supported") != "n/a"]
    scores = {"claims": len(claims), "abstained": bool(verdict.get("abstained"))}
    if claims:
        scores["groundedness"] = statistics.mean(SCORE.get(c.get("supported", "no"), 0.0) for c in claims)
        scores["citation_coverage"] = statistics.mean(1.0 if c.get("cited") else 0.0 for c in claims)
        cited = [c for c in claims if c.get("cited")]
        if cited:
            scores["citation_accuracy"] = statistics.mean(1.0 if c.get("citation_ok") else 0.0 for c in cited)
    return scores, model


def _to_langfuse(trace_id: str | None, scores: dict) -> None:
    from services import tracing

    lf = tracing.langfuse_client()
    if lf is None or not trace_id:
        return
    try:
        for name in ("groundedness", "citation_accuracy"):
            if name in scores:
                lf.create_score(trace_id=trace_id, name=f"live_{name}", value=float(scores[name]), data_type="NUMERIC")
    except Exception as e:  # noqa: BLE001 — the score is kept in the database either way
        logger.debug("Langfuse live score failed: %s", e)


def run(day: datetime.date | None = None, sample: int = SAMPLE) -> dict:
    """Judge up to `sample` of `day`'s answers (default: yesterday, UTC). Safe to rerun: judged answers are skipped."""
    day = day or yesterday()
    db = SessionLocal()
    try:
        cands = _candidates(db, day)
        random.Random(day.isoformat()).shuffle(cands)            # a fair sample, the same one on a rerun
        cands = cands[:sample]
        rows = [(m.id, m.mode, m.content, m.trace_id, json.loads(m.sources), q, doc) for m, q, doc in cands]
        db.commit()                                              # release the connection during the judge calls
        judged, skipped = 0, 0
        for mid, mode, answer, trace_id, sources, question, doc_id in rows:
            passages = _passages(doc_id, sources)
            out = judge(question, answer, passages) if passages else None
            if out is None:
                skipped += 1
                continue
            scores, model = out
            db.merge(LiveScore(message_id=mid, day=day.isoformat(), mode=mode, claims=scores["claims"],
                               groundedness=scores.get("groundedness"), citation_accuracy=scores.get("citation_accuracy"),
                               citation_coverage=scores.get("citation_coverage"), abstained=int(scores["abstained"]),
                               judge=model))
            db.commit()
            _to_langfuse(trace_id, scores)
            judged += 1
        return {"day": day.isoformat(), "candidates": len(cands), "judged": judged, "skipped": skipped}
    finally:
        db.close()


def summary(days: int = 30) -> dict:
    """Public aggregates per day (no content): answers judged, mean groundedness, citation accuracy and coverage,
    abstention rate, judge models."""
    since = (yesterday() - datetime.timedelta(days=days - 1)).isoformat()
    db = SessionLocal()
    try:
        rows = db.query(LiveScore).filter(LiveScore.day >= since).all()
    finally:
        db.close()
    by_day: dict[str, list[LiveScore]] = {}
    for r in rows:
        by_day.setdefault(r.day, []).append(r)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 3) if xs else None

    out = [{"day": d, "answers": len(rs), "groundedness": mean(r.groundedness for r in rs),
            "citation_accuracy": mean(r.citation_accuracy for r in rs), "citation_coverage": mean(r.citation_coverage for r in rs),
            "abstained": round(sum(r.abstained or 0 for r in rs) / len(rs), 3), "judges": sorted({r.judge for r in rs if r.judge})}
           for d, rs in sorted(by_day.items())]
    total = [r for rs in by_day.values() for r in rs]
    return {"days": days, "sample_per_day": SAMPLE, "answers": len(total),
            "groundedness": mean(r.groundedness for r in total), "citation_accuracy": mean(r.citation_accuracy for r in total),
            "by_day": out}
