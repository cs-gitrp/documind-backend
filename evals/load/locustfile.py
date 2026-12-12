"""
R5 load test against the scaled profile (deploy/scale/): many visitors asking about the Northwind demo document
through the load balancer. Runs in the compose `locust` service:

    docker compose -f deploy/scale/docker-compose.yml --profile load run --rm \
        -e USERS=40 -e RUN_TIME=120s -e RUN_NAME=replicas-2 locust

Each simulated visitor is its own client (X-Client-Id), asks one of the same 20 questions as evals/load/run.py,
reads the streamed answer to the end, then waits 1-3 s. Reported per request type:
  "chat: first text"   time to the first answer text (what a visitor feels)
  "chat: full answer"  time to the end of the stream
  "health"             light requests mixed in (1 in 10), to see the LB spread them
A 429 (burst limit) counts as a failure only if LIMITS_ENABLED is on and it wasn't expected.

The LLM is the load-test provider (FAKE_LLM=1: a canned answer streamed at a realistic pace), so this measures
DocuMind (retrieval, rerank, prompt, guard, streaming, database) and spends no free-tier quota.
"""

from __future__ import annotations

import random
import time
import uuid

from locust import HttpUser, between, events, task
from questions import (  # noqa: I001  (evals/load/questions.py, shared with run.py)
    NORTHWIND,
    QUESTIONS,
)


class Visitor(HttpUser):
    wait_time = between(1, 3)

    def on_start(self) -> None:
        self.client_id = f"locust-{uuid.uuid4().hex[:10]}"

    @task(9)
    def ask(self) -> None:
        q = random.choice(QUESTIONS)
        t0 = time.perf_counter()
        first = None
        size = 0
        try:
            with self.client.post("/api/chat/", json={"query": q, "document_id": NORTHWIND, "mode": "rag"},
                                  headers={"X-Client-Id": self.client_id}, stream=True, catch_response=True,
                                  name="chat: request", timeout=120) as r:
                if r.status_code != 200:
                    r.failure(f"HTTP {r.status_code}")
                    return
                for chunk in r.iter_content(chunk_size=None, decode_unicode=True):
                    size += len(chunk)
                    text = chunk.split("⟦")[0].split("__SESSION_ID__")[0].strip()
                    if first is None and text:
                        first = time.perf_counter() - t0
                r.success()
        except Exception as e:  # noqa: BLE001
            events.request.fire(request_type="POST", name="chat: full answer", response_time=0, response_length=0,
                                exception=e)
            return
        total = time.perf_counter() - t0
        events.request.fire(request_type="POST", name="chat: first text", response_time=(first or total) * 1000,
                            response_length=0, exception=None)
        events.request.fire(request_type="POST", name="chat: full answer", response_time=total * 1000,
                            response_length=size, exception=None)

    @task(1)
    def health(self) -> None:
        self.client.get("/health", name="health")
