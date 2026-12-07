# ADR 0001: Jobs queue in the database; Redis only for shared counters; no Kafka

- Status: accepted, 5 Dec 2026
- Context: R5 scale and resilience (docs/product/PRD.md, TRD §13 Phase 7)

## The problem

DocuMind's heavy work is indexing uploads (OCR on scans: about 4 s a page on CPU) and generating views
(briefs, maps, quizzes, templates). When it ran in threads started per request, a burst of uploads slowed
every chat answer, and a restart lost everything in flight. The work has to queue: bounded, fair, ordered by
priority, visible ("3rd in line"), idempotent, and able to survive restarts. The same code must run as one
container on a free Hugging Face Space and as several processes behind a load balancer (deploy/scale/).

## What we need from a queue

| Need | Why |
|---|---|
| Priority (an upload before a background brief) | A visitor waiting on an upload shouldn't queue behind work nobody is watching |
| Fairness per client | One person's 10 uploads mustn't block someone else's one |
| Place in line, cancel, idempotency keys | The UI shows "3rd in line"; a double-clicked upload runs once |
| Exactly one runner per job, recovery when a runner dies | Two replicas must not index the same file; a crash mustn't lose the job |
| Job state in the same transaction as the document | "indexed" and "job done" can never disagree |
| One process on a free Space, several in the scaled profile | Same code, two deployments |

Volume: tens to low hundreds of jobs a day, each seconds to minutes long.

## Options

**Kafka.** Built for high-throughput ordered event streams with many consumers and replay. It gives none of
the needs above directly: no priorities (a partition is FIFO), no per-client fairness, no "place in line",
no per-message cancel, and per-job acknowledgement means building a job tracker next to it anyway. It adds
a cluster to run (brokers, and ZooKeeper or KRaft), which a free Space can't host and which costs money
anywhere else. Our volume is about six orders of magnitude below where it pays off.

**Redis as the queue (lists, streams, RQ / Celery).** Light and fast, and we run Redis in the scaled profile
anyway. But the job's state would live apart from the document it changes: a crash between the two writes
leaves them disagreeing, and Redis without persistence (how we run it: only short-lived keys) loses queued
work on restart. It's also absent on the Space, so the single-container setup would need a second code path.

**The database (chosen).** A `jobs` table: priority, then per-client fairness, then age; a job is claimed by
a conditional `UPDATE … WHERE status = 'queued'` (one winner on SQLite and PostgreSQL alike); the runner
holds a lease, refreshed by a heartbeat every 5 s, and any process re-queues jobs whose lease went stale for
30 s (after 2 attempts the job fails with a reason). Place in line, cancel and idempotency are plain queries.
Workers poll every 2 s; at our volume that costs nothing, and the 2 s is invisible next to indexing times.

## Decision

- The job queue is the `jobs` table (services/queue.py), on SQLite in one container and PostgreSQL when scaled.
- Redis holds only short-lived shared state that must be the same on every replica: burst-limit token buckets
  (taken atomically by a Lua script) and circuit-breaker cool-downs (services/shared.py). It's optional: with
  REDIS_URL unset or Redis down, each process uses its own memory and says so in /health.
- No Kafka. Nothing in DocuMind is an event stream.

## Consequences

- One code path for both deployments; the scaled profile adds PostgreSQL and Redis, nothing else.
- Recovery after a crash takes up to 30 s (the lease) instead of being immediate at startup. In exchange, a
  restarting replica never re-queues a job another process is still running.
- Polling adds up to 2 s before a job starts on the worker; an in-process enqueue still wakes local workers at once.
- Revisit if: jobs reach thousands an hour, other systems need to consume DocuMind's events (analytics,
  webhooks), or replay of history becomes a feature. Then a log like Kafka (or Redpanda) earns its keep, with
  the jobs table still tracking each job's state.
