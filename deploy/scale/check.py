"""
End-to-end checks of the scaled profile, through the load balancer (python deploy/scale/check.py [base]).

1. requests are spread over the API replicas (each /health names its process);
2. a question about the demo document is answered and streamed;
3. the burst limit is one limit across replicas: the 7th question in a minute from one client is refused
   although consecutive questions land on different replicas;
4. an upload is indexed by the worker (API replicas run no jobs) and is listed by every replica.
"""

from __future__ import annotations

import sys
import time
import uuid

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
NORTHWIND = "afd1dc4e-3424-5120-8616-a355c269fa5a"


def ok(cond: bool, what: str) -> None:
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        sys.exit(1)


def main() -> None:
    c = httpx.Client(base_url=BASE, timeout=120)
    seen = {c.get("/health").json()["instance"] for _ in range(12)}
    ok(len(seen) >= 2, f"requests spread over {len(seen)} replicas: {sorted(s.split(':')[0] for s in seen)}")
    h = c.get("/health").json()
    ok(h["redis"] == "up" and h["queue"]["workers"] == 0, "API replicas: Redis up, no job workers of their own")

    client = f"check-{uuid.uuid4().hex[:8]}"
    t0 = time.time()                                       # the worker seeds the demo documents after it starts
    while time.time() - t0 < 180 and not any(d["id"] == NORTHWIND and d["status"] == "indexed"
                                             for d in c.get("/api/documents/", headers={"X-Client-Id": client}).json()):
        time.sleep(2)
    with c.stream("POST", "/api/chat/", json={"query": "What was Northwind's revenue in Q3 2026?", "document_id": NORTHWIND,
                                             "mode": "rag"}, headers={"X-Client-Id": client}) as r:
        body = "".join(r.iter_text())
    ok(r.status_code == 200 and "__SESSION_ID__" in body, "a question through the LB is answered and streamed")

    codes = []
    for i in range(7):
        r = c.post("/api/chat/", json={"query": f"Question {i} about revenue?", "document_id": NORTHWIND, "mode": "rag"},
                   headers={"X-Client-Id": client + "-burst"})
        codes.append(r.status_code)
    ok(codes[:6] == [200] * 6 and codes[6] == 429, f"burst limit shared across replicas: {codes}")
    ok(r.headers.get("retry-after", "").isdigit(), f"the refusal says when to retry: Retry-After {r.headers.get('retry-after')}")

    up = f"check-up-{uuid.uuid4().hex[:8]}"
    text = ("Quarterly notes. The Lisbon office opened in March. The team counts 14 engineers. " * 30).encode()
    r = c.post("/api/documents/upload", files={"file": ("lisbon.txt", text, "text/plain")}, headers={"X-Client-Id": up})
    ok(r.status_code == 200, f"upload accepted by a replica ({r.status_code})")
    doc = r.json()["id"]
    t0 = time.time()
    status = None
    while time.time() - t0 < 120:
        docs = c.get("/api/documents/", headers={"X-Client-Id": up}).json()
        status = next((d["status"] for d in docs if d["id"] == doc), None)
        if status in ("indexed", "failed"):
            break
        time.sleep(1)
    ok(status == "indexed", f"indexed by the worker in {time.time() - t0:.1f} s")
    views = {c.get("/health").json()["instance"]: any(d["id"] == doc for d in c.get("/api/documents/", headers={"X-Client-Id": up}).json())
             for _ in range(8)}
    ok(all(views.values()), "every replica lists the new document (one database, one volume)")
    print("all checks passed")


if __name__ == "__main__":
    main()
