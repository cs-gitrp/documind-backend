"""
Failure checks of the scaled profile (python deploy/scale/failover.py <scanned.pdf>). Uses the docker CLI.

1. The worker is killed while it OCRs a scanned PDF. Docker restarts it; the job's lease (no heartbeat for
   JOB_LEASE_SECONDS) runs out, a sweep queues it again, and the document is indexed: nothing is lost and
   nothing runs twice.
2. Redis is stopped. Questions are still answered (each replica falls back to its own limits) and /health
   says "down"; when Redis is back, /health says "up" again.
"""

from __future__ import annotations

import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx

BASE = "http://127.0.0.1:8080"
COMPOSE = ["docker", "compose", "-f", str(Path(__file__).with_name("docker-compose.yml"))]
NORTHWIND = "afd1dc4e-3424-5120-8616-a355c269fa5a"


def sh(*args: str) -> str:
    return subprocess.run(list(args), capture_output=True, text=True, check=True).stdout.strip()


def job(c: httpx.Client, doc: str) -> dict:
    """The document's job row, read through psql in the postgres container."""
    out = sh(*COMPOSE, "exec", "-T", "postgres", "psql", "-U", "documind", "-d", "documind", "-At", "-F", "|", "-c",
             f"SELECT status, attempts, owner, error FROM jobs WHERE ref = '{doc}' AND kind = 'ingest' ORDER BY created_at DESC LIMIT 1")
    status, attempts, owner, error = (out.split("|") + ["", "", "", ""])[:4]
    return {"status": status, "attempts": attempts, "owner": owner, "error": error}


def worker_kill(scan: Path) -> None:
    c = httpx.Client(base_url=BASE, timeout=120)
    client = f"failover-{uuid.uuid4().hex[:6]}"
    r = c.post("/api/documents/upload", files={"file": (scan.name, scan.read_bytes(), "application/pdf")},
               headers={"X-Client-Id": client})
    r.raise_for_status()
    doc = r.json()["id"]
    t0 = time.time()
    while job(c, doc)["status"] != "running":
        time.sleep(0.5)
    time.sleep(8)                                          # a few pages into the OCR
    before = job(c, doc)
    worker = sh(*COMPOSE, "ps", "-q", "worker")
    sh("docker", "kill", worker)
    killed = time.time()
    print(f"worker killed {killed - t0:.0f} s after upload while the job ran (attempt {before['attempts']}, "
          f"owner {before['owner'].split(':')[0]})", flush=True)
    # Docker doesn't auto-restart a container stopped with `docker kill` (that counts as a manual stop), so
    # start it again, as the restart policy does after a real crash.
    sh("docker", "start", worker)
    status, requeued_at = None, None
    while time.time() - killed < 900:
        j = job(c, doc)
        if requeued_at is None and (j["owner"] != before["owner"] or j["status"] == "queued"):
            requeued_at = time.time()
            print(f"  lease expired; job queued again {requeued_at - killed:.0f} s after the kill", flush=True)
        docs = c.get("/api/documents/", headers={"X-Client-Id": client}).json()
        status = next((d["status"] for d in docs if d["id"] == doc), None)
        if status in ("indexed", "failed"):
            break
        time.sleep(2)
    after = job(c, doc)
    print(f"  document {status} {time.time() - killed:.0f} s after the kill; job {after['status']}, "
          f"attempt {after['attempts']}, new owner {after['owner'].split(':')[0]}", flush=True)
    assert status == "indexed" and after["status"] == "done" and after["attempts"] == "2", after


def redis_down() -> None:
    c = httpx.Client(base_url=BASE, timeout=120)
    sh(*COMPOSE, "stop", "redis")
    try:
        client = f"noredis-{uuid.uuid4().hex[:6]}"
        codes = []
        for i in range(3):
            r = c.post("/api/chat/", json={"query": f"What was revenue in Q3? ({i})", "document_id": NORTHWIND, "mode": "rag"},
                       headers={"X-Client-Id": client})
            codes.append(r.status_code)
        states = {c.get("/health").json()["redis"] for _ in range(6)}
        print(f"redis stopped: answers {codes}, /health redis {sorted(states)}", flush=True)
        assert codes == [200, 200, 200] and states == {"down"}, (codes, states)
    finally:
        sh(*COMPOSE, "start", "redis")
    time.sleep(15)                                          # replicas retry Redis every 10 s
    for i in range(4):                                      # a request on each replica notices it's back
        c.post("/api/chat/", json={"query": f"Revenue? ({i})", "document_id": NORTHWIND, "mode": "rag"},
               headers={"X-Client-Id": f"back-{i}"})
    states = {c.get("/health").json()["redis"] for _ in range(6)}
    print(f"redis started again: /health redis {sorted(states)}", flush=True)
    assert states == {"up"}, states


if __name__ == "__main__":
    worker_kill(Path(sys.argv[1]))
    redis_down()
    print("all failure checks passed")
