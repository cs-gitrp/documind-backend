"""R5 job queue: priorities, fairness, idempotency, atomic claims, restarts, positions, bounded real workers."""

import json
import threading
import time
import uuid

import pytest

from models.database import DocArtifact, Document, SessionLocal, init_db
from services import queue
from services.queue import Job

init_db()


@pytest.fixture(autouse=True)
def clean_queue():
    """Each test sees an empty queue (other tests' finished jobs are irrelevant; waiting ones would be claimed)."""
    db = SessionLocal()
    db.query(Job).filter(Job.status.in_(("queued", "running"))).delete(synchronize_session=False)
    db.commit()
    db.close()
    yield
    db = SessionLocal()
    db.query(Job).filter(Job.kind.like("t-%")).delete(synchronize_session=False)
    db.commit()
    db.close()


def _queued(kind, ref, client, priority, created=None):
    """A waiting job, added directly (enqueue would run it inline in tests)."""
    db = SessionLocal()
    j = Job(key=f"{kind}:{ref}", kind=kind, ref=ref, client_id=client, priority=priority, payload="{}")
    if created:
        j.created_at = created
    db.add(j)
    db.commit()
    jid = j.id
    db.close()
    return jid


def _ref(job_id):
    db = SessionLocal()
    try:
        return db.get(Job, job_id).ref
    finally:
        db.close()


def test_claims_follow_priority_then_age():
    import datetime as dt

    t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    _queued("t-a", "bg", "c1", queue.PRIORITY_BACKGROUND, t0)
    _queued("t-a", "asked", "c1", queue.PRIORITY_REQUESTED, t0 + dt.timedelta(seconds=1))
    _queued("t-a", "upload-late", "c2", queue.PRIORITY_UPLOAD, t0 + dt.timedelta(seconds=3))
    _queued("t-a", "upload-early", "c3", queue.PRIORITY_UPLOAD, t0 + dt.timedelta(seconds=2))
    order = [_ref(queue._claim()) for _ in range(4)]
    assert order == ["upload-early", "upload-late", "asked", "bg"]
    assert queue._claim() is None


def test_one_clients_batch_does_not_block_another_client():
    import datetime as dt

    t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    for i in range(3):
        _queued("t-f", f"a{i}", "alice", queue.PRIORITY_UPLOAD, t0 + dt.timedelta(seconds=i))
    _queued("t-f", "b0", "bob", queue.PRIORITY_UPLOAD, t0 + dt.timedelta(seconds=10))     # last in line by age
    first = _ref(queue._claim())                       # alice's oldest starts
    second = _ref(queue._claim())                      # alice has one running, bob none: bob goes next
    assert (first, second) == ("a0", "b0")
    assert _ref(queue._claim()) == "a1"


def test_enqueuing_the_same_work_twice_returns_the_same_job(monkeypatch):
    monkeypatch.setenv("JOBS_INLINE", "0")
    ref = str(uuid.uuid4())
    a = queue.enqueue("t-i", ref, client_id="c")
    b = queue.enqueue("t-i", ref, client_id="c")
    assert a == b
    queue._finish(a, "done")
    c = queue.enqueue("t-i", ref, client_id="c")       # finished before: it may run again
    assert c != a


def test_two_workers_never_claim_the_same_job():
    for i in range(20):
        _queued("t-r", f"r{i}", f"c{i}", queue.PRIORITY_REQUESTED)
    got, lock = [], threading.Lock()

    def worker():
        while (jid := queue._claim()) is not None:
            with lock:
                got.append(jid)
    ts = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(got) == 20 and len(set(got)) == 20


def test_a_failing_handler_fails_its_job_only(monkeypatch):
    monkeypatch.setitem(queue._handlers, "t-boom", lambda job: (_ for _ in ()).throw(RuntimeError("kaput")))
    ran = []
    monkeypatch.setitem(queue._handlers, "t-ok", lambda job: ran.append(job.ref))
    bad = queue.enqueue("t-boom", "x1")                # inline
    good = queue.enqueue("t-ok", "x2")
    db = SessionLocal()
    assert db.get(Job, bad).status == "failed" and "kaput" in db.get(Job, bad).error
    assert db.get(Job, good).status == "done" and ran == ["x2"]
    db.close()


def test_restart_requeues_running_jobs_and_gives_up_after_two_attempts():
    a = _queued("t-s", "first-try", "c", 0)
    b = _queued("t-s", "second-try", "c", 0)
    db = SessionLocal()
    db.get(Job, a).status, db.get(Job, a).attempts = "running", 1
    db.get(Job, b).status, db.get(Job, b).attempts = "running", queue.MAX_ATTEMPTS
    db.commit()
    db.close()
    out = queue.recover()
    db = SessionLocal()
    assert db.get(Job, a).status == "queued" and db.get(Job, b).status == "failed"
    db.close()
    assert out["requeued"] == 1 and out["failed"] == 1


def test_restart_resumes_documents_and_views_that_have_a_job_and_fails_the_rest():
    from services import persistence

    with_job, without = str(uuid.uuid4()), str(uuid.uuid4())
    art_with, art_without = str(uuid.uuid4()), str(uuid.uuid4())
    db = SessionLocal()
    for d in (with_job, without):
        db.add(Document(id=d, filename="x.pdf", file_type="pdf", status="processing", client_id="restart"))
    db.add(DocArtifact(id=art_with, doc_id=with_job, kind="brief", params_hash="h1", params="{}", status="running", client_id="restart"))
    db.add(DocArtifact(id=art_without, doc_id=with_job, kind="brief", params_hash="h2", params="{}", status="running", client_id="restart"))
    db.commit()
    db.close()
    _queued("t-ingest", with_job, "restart", 0)
    jid = _queued("t-artifact", art_with, "restart", 1)
    db = SessionLocal()
    db.get(Job, jid).status, db.get(Job, jid).attempts = "running", 1
    db.commit()
    db.close()
    persistence.recover_interrupted()
    db = SessionLocal()
    try:
        assert db.get(Document, with_job).status == "processing"          # its job waits: indexing resumes
        assert db.get(Document, without).status == "failed"               # no job: it can't finish
        assert db.get(DocArtifact, art_with).status == "queued"
        assert db.get(DocArtifact, art_without).status == "failed"
        assert db.get(Job, jid).status == "queued"
    finally:
        db.close()


def test_queue_position_counts_the_jobs_ahead():
    import datetime as dt

    t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    _queued("t-p", "up", "c1", queue.PRIORITY_UPLOAD, t0 + dt.timedelta(seconds=5))
    _queued("t-p", "asked-early", "c2", queue.PRIORITY_REQUESTED, t0)
    mine = _queued("t-p", "mine", "c3", queue.PRIORITY_REQUESTED, t0 + dt.timedelta(seconds=1))
    assert queue.position("mine") == 3                  # 2 start first: the upload and the earlier request
    assert queue.position("up") == 1                    # next to start, but not running: never 0
    assert queue.position("nothing-here") is None
    db = SessionLocal()
    db.get(Job, mine).status = "running"
    db.commit()
    db.close()
    assert queue.position("mine") == 0


def test_real_workers_are_bounded_and_drain_the_queue(monkeypatch):
    monkeypatch.setenv("JOBS_INLINE", "0")
    active, peak, done, lock = [0], [0], [], threading.Lock()

    def slow(job):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.3)
        with lock:
            active[0] -= 1
            done.append(job.ref)
    monkeypatch.setitem(queue._handlers, "t-w", slow)
    queue.start(workers=2)
    try:
        for i in range(6):
            queue.enqueue("t-w", f"w{i}-{uuid.uuid4()}", client_id=f"c{i % 3}")
        deadline = time.time() + 15
        while len(done) < 6 and time.time() < deadline:
            time.sleep(0.1)
    finally:
        queue.stop()
    assert len(done) == 6 and peak[0] == 2              # never more than the 2 workers at once
    assert queue.stats()["workers"] == 0


def test_an_artifact_job_is_rebuilt_from_its_row_after_a_restart(monkeypatch):
    from services import artifacts, jobs

    built = []

    @artifacts.register("t-view", version="1")
    def build_view(doc, params, report):
        built.append((doc.id, params))
        return jobs.BuildOutput(payload={"ok": True})

    doc_id, art_id = str(uuid.uuid4()), str(uuid.uuid4())
    db = SessionLocal()
    db.add(Document(id=doc_id, filename="x.txt", file_type="txt", status="indexed", client_id="rb"))
    db.add(DocArtifact(id=art_id, doc_id=doc_id, kind="t-view", params_hash="h", params=json.dumps({"a": "1"}),
                       status="queued", client_id="rb"))
    db.commit()
    db.close()
    jobs._builders.pop(art_id, None)                     # a new process: the closure is gone
    queue.enqueue("artifact", art_id, client_id="rb")    # inline: runs through jobs._artifact_job
    db = SessionLocal()
    try:
        row = db.get(DocArtifact, art_id)
        assert row.status == "ready" and json.loads(row.payload) == {"ok": True}
    finally:
        db.close()
    assert built == [(doc_id, {"a": "1"})]
    artifacts.KINDS.pop("t-view", None)


def test_an_artifact_whose_document_is_gone_fails_cleanly():
    from services import jobs

    art_id = str(uuid.uuid4())
    db = SessionLocal()
    db.add(DocArtifact(id=art_id, doc_id="no-such-doc", kind="brief", params_hash="h", params="{}", status="queued", client_id="g"))
    db.commit()
    db.close()
    jobs._builders.pop(art_id, None)
    queue.enqueue("artifact", art_id)
    db = SessionLocal()
    try:
        assert db.get(DocArtifact, art_id).status == "failed"
    finally:
        db.close()


def test_the_auto_brief_runs_at_background_priority(monkeypatch):
    from services import jobs

    monkeypatch.setenv("JOBS_INLINE", "0")
    art_id = str(uuid.uuid4())
    db = SessionLocal()
    db.add(DocArtifact(id=art_id, doc_id="d", kind="brief", params_hash="h", params="{}", status="queued", client_id="p"))
    db.commit()
    db.close()
    with jobs.background():
        jobs.submit(art_id, lambda report: None)
    jobs.submit(art_id + "-x", lambda report: None)     # outside: a requested view
    db = SessionLocal()
    try:
        assert db.query(Job).filter(Job.ref == art_id).one().priority == queue.PRIORITY_BACKGROUND
        assert db.query(Job).filter(Job.ref == art_id + "-x").one().priority == queue.PRIORITY_REQUESTED
        db.query(Job).filter(Job.ref.in_((art_id, art_id + "-x"))).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()
        jobs._builders.pop(art_id, None)
        jobs._builders.pop(art_id + "-x", None)


def test_background_work_never_takes_the_last_worker(monkeypatch):
    monkeypatch.setenv("JOB_WORKERS", "2")
    a = _queued("t-b", "brief-1", "c1", queue.PRIORITY_BACKGROUND)
    _queued("t-b", "brief-2", "c2", queue.PRIORITY_BACKGROUND)
    assert queue._claim() == a                         # one worker may write a brief
    assert queue._claim() is None                      # the second brief waits: the last worker stays free
    up = _queued("t-b", "upload", "c3", queue.PRIORITY_UPLOAD)
    assert queue._claim() == up                        # an upload starts at once


def test_with_one_worker_background_work_still_runs(monkeypatch):
    monkeypatch.setenv("JOB_WORKERS", "1")
    a = _queued("t-b1", "brief", "c1", queue.PRIORITY_BACKGROUND)
    assert queue._claim() == a
