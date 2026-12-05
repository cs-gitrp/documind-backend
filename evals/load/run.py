"""
R5 load test: does chat stay responsive while scanned PDFs are being indexed? (PLAN day 51b: "chat stays responsive
during 10 concurrent scanned uploads".)

    # a server with the load-test LLM (canned answer streamed at a realistic pace, no free-tier quota used):
    FAKE_LLM=1 LLM_PROVIDERS=fake FEATURE_ANSWER_CACHE=0 FEATURE_WEB_LOOKUP=0 LIMITS_ENABLED=0 JOB_WORKERS=2 \
        uvicorn main:app --port 8000
    python -m evals.load.run <label> --scans DIR [--uploads 10]   # label: e.g. idle | queue-2 | unbounded-10

Chat: 20 different questions about the shared Northwind demo document, 2 users at a time, through the real RAG
path (hybrid retrieval, rerank, prompt, guard, streaming). Measured: time to the first answer text (TTFA) and to
the full answer, p50 / p95. With --uploads N, N scanned PDFs (from DIR, 5 clients) are uploaded at the same moment
the questions start; also measured: time until every upload is indexed. Results merge into evals/load/results.json
by label, so one file compares an idle server, the queue (2 workers) and unbounded indexing (10 workers, like the
old one-thread-per-upload behaviour).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
NORTHWIND = "afd1dc4e-3424-5120-8616-a355c269fa5a"
QUESTIONS = [
    "What was Northwind's revenue in Q3 2026?", "How fast did revenue grow year over year?",
    "What drove growth this quarter?", "What share of revenue comes from Atlas?",
    "What was the gross margin?", "How did net revenue retention change?",
    "Where was customer churn concentrated?", "What is happening to the Starter plan?",
    "How many employees are planned by year end?", "How many data engineering roles are open?",
    "What risks does the review mention?", "What is the outlook for next quarter?",
    "Which product line matters most?", "What happened with the Frankfurt region?",
    "When is the SOC 2 re-certification due?", "What did the company say about costs?",
    "Who are the main customers mentioned?", "What is the plan for Atlas 4.0?",
    "How did operating expenses change?", "What does the review say about hiring?",
]


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))], 3) if xs else 0.0


def ask(base: str, q: str, client: str) -> dict:
    t0 = time.perf_counter()
    first = None
    with httpx.stream("POST", f"{base}/api/chat/", json={"query": q, "document_id": NORTHWIND, "mode": "rag"},
                      headers={"X-Client-Id": client}, timeout=180) as r:
        if r.status_code != 200:
            return {"status": r.status_code}
        for chunk in r.iter_text():
            text = chunk.split("⟦")[0].split("__SESSION_ID__")[0].strip()
            if first is None and text:
                first = time.perf_counter() - t0
    return {"status": 200, "ttfa": first if first is not None else time.perf_counter() - t0, "total": time.perf_counter() - t0}


def chat_load(base: str, users: int = 2) -> list[dict]:
    out, lock, todo = [], threading.Lock(), list(enumerate(QUESTIONS))

    def user(u: int) -> None:
        while True:
            with lock:
                if not todo:
                    return
                i, q = todo.pop(0)
            res = ask(base, q, f"load-chat-{u}")
            with lock:
                out.append({"i": i, **res})
    ts = [threading.Thread(target=user, args=(u,)) for u in range(users)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return out


def uploads(base: str, scans: list[Path], n: int) -> tuple[list[tuple[str, str]], float]:
    """Start n uploads at once (5 clients); returns [(client, doc id)] and the time they were all accepted."""
    ids, lock = [], threading.Lock()

    def up(k: int) -> None:
        f = scans[k % len(scans)]
        client = f"load-up-{k % 5}"
        r = httpx.post(f"{base}/api/documents/upload", files={"file": (f"load{k}-{f.name}", f.read_bytes(), "application/pdf")},
                       headers={"X-Client-Id": client}, timeout=60)
        with lock:
            ids.append((client, r.json()["id"]))
    t0 = time.perf_counter()
    ts = [threading.Thread(target=up, args=(k,)) for k in range(n)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return ids, time.perf_counter() - t0


def wait_indexed(base: str, ids: list[tuple[str, str]], t0: float, timeout: float = 1800) -> dict:
    done: dict[str, float] = {}
    while len(done) < len(ids) and time.perf_counter() - t0 < timeout:
        for client in {c for c, _ in ids}:
            for d in httpx.get(f"{base}/api/documents/", headers={"X-Client-Id": client}, timeout=30).json():
                if d["id"] in dict((i, c) for c, i in ids) and d["status"] in ("indexed", "failed") and d["id"] not in done:
                    done[d["id"]] = time.perf_counter() - t0
        time.sleep(2)
    return {"indexed": len(done), "of": len(ids), "all_done_s": round(max(done.values()), 1) if done else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--scans", default="")
    ap.add_argument("--uploads", type=int, default=0)
    args = ap.parse_args()
    health = httpx.get(f"{args.base}/health", timeout=10).json()
    t0 = time.perf_counter()
    ids = []
    if args.uploads:
        scans = sorted(Path(args.scans).glob("*.pdf"))
        ids, accepted = uploads(args.base, scans, args.uploads)
        print(f"{len(ids)} uploads accepted in {accepted:.1f} s", flush=True)
    rows = chat_load(args.base)
    ok = [r for r in rows if r.get("status") == 200]
    res = {"label": args.label, "uploads": args.uploads, "questions": len(rows), "ok": len(ok),
           "ttfa_p50_s": pct([r["ttfa"] for r in ok], 0.5), "ttfa_p95_s": pct([r["ttfa"] for r in ok], 0.95),
           "total_p50_s": pct([r["total"] for r in ok], 0.5), "total_p95_s": pct([r["total"] for r in ok], 0.95),
           "chat_wall_s": round(time.perf_counter() - t0, 1), "jobs": health.get("queue")}
    if ids:
        res["indexing"] = wait_indexed(args.base, ids, t0)
    print(json.dumps(res, indent=1), flush=True)
    path = HERE / "results.json"
    allres = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    allres[args.label] = res
    path.write_text(json.dumps(allres, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
