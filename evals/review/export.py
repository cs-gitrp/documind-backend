"""
Export thumbs-down answers for manual review (PRD R1: "thumbs-down cases flow into a review set").

    python -m evals.review.export                 # from the live data mirror (needs HF_DATA_REPO + token)
    python -m evals.review.export --db data/documind.db

Writes evals/review/cases.jsonl (git-ignored: it holds user questions and answers). Label a case
by adding "label": "model_wrong" | "retrieval_miss" | "fair" and "note". Reviewed cases inform new,
separate eval sets; they are never added to the benchmark (no tuning on the benchmark).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from pathlib import Path

OUT = Path(__file__).with_name("cases.jsonl")

QUERY = """
SELECT f.message_id, f.rating, f.reason, f.comment, f.mode, f.updated_at, m.content, m.sources, m.session_id, m.created_at,
       (SELECT q.content FROM messages q WHERE q.session_id = m.session_id AND q.role = 'user'
          AND q.created_at <= m.created_at ORDER BY q.created_at DESC LIMIT 1) AS question
FROM feedback f JOIN messages m ON m.id = f.message_id
WHERE f.rating = -1
ORDER BY f.updated_at DESC
"""


def _db_from_mirror(dst: Path) -> Path:
    from huggingface_hub import hf_hub_download

    from services import persistence

    if not persistence.repo() or not persistence.token():
        raise SystemExit("Set HF_DATA_REPO and DOCUMIND_DATA_TOKEN, or pass --db.")
    return Path(hf_hub_download(persistence.repo(), persistence.DB_IN_REPO, repo_type="dataset",
                                token=persistence.token(), local_dir=dst))


def export(db_path: Path, out: Path = OUT) -> int:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(QUERY).fetchall()
    finally:
        con.close()
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            sources = json.loads(r["sources"]) if r["sources"] else []
            f.write(json.dumps({
                "message_id": r["message_id"], "mode": r["mode"], "reason": r["reason"], "comment": r["comment"],
                "when": r["updated_at"], "question": r["question"], "answer": r["content"],
                "sources": [{"page": s.get("page"), "rerank_score": s.get("rerank_score"), "text": s.get("text")} for s in sources],
                "label": None, "note": None,
            }, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> None:
    import config  # noqa: F401  (loads .env)

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--db", type=Path, help="a local documind.db (default: download from the data mirror)")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        db = args.db or _db_from_mirror(Path(tmp))
        n = export(db)
    print(f"{n} thumbs-down case(s) -> {OUT} (git-ignored; contains user content)")


if __name__ == "__main__":
    main()
