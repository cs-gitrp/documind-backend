"""
Keep the demo's data across restarts by mirroring it to a private Hugging Face dataset.

The free Space's disk is wiped on every restart and redeploy. With HF_DATA_REPO and
HF_DATA_TOKEN set, the app:

* restore():  at startup, downloads the database, uploads and indexes from the dataset
* sync():     about once a minute, commits only what changed (a consistent SQLite
              snapshot plus new/removed files); nothing is sent when nothing changed
* clear_history(): squashes the dataset's git history after changes, so deleted files and
              chats are really gone (they otherwise stay reachable in old commits)
* prune():    deletes visitors' documents and chats older than RETENTION_DAYS (7)

The shared demo documents are never pruned. Without the env vars every function is a
no-op, so local development and tests are unaffected.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from pathlib import Path

from config import ARTIFACT_DIR, DATABASE_URL, INDEX_DIR, UPLOAD_DIR

logger = logging.getLogger(__name__)

RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "7"))
DB_IN_REPO = "documind.db"
_DIRS = {"uploads": UPLOAD_DIR, "indexes": INDEX_DIR, "artifacts": ARTIFACT_DIR}
_lock = threading.Lock()
_synced: dict[str, tuple] = {}       # path in repo -> (size, mtime_ns) or ("sha", digest) at the last sync
# Reported by /health so the mirror can be checked without reading logs (no secrets in here).
STATUS: dict = {"restored": None, "last_sync": None, "history_cleared": None, "last_error": None}
# Every commit leaves the files and the database before it in the history. 15 minutes keeps a busy day well under the
# Hub's commit limit (128 an hour, and a sync a minute uses up to 60).
HISTORY_SECONDS = int(os.getenv("HISTORY_SECONDS", "900"))
_old_versions = True                 # until proven otherwise: an earlier process may have stopped before it cleared them
_last_cleared: float | None = None

# ── Encryption at rest (DATA_ENCRYPTION_KEY) ──
# What leaves the Space (database, uploads, indexes) is encrypted with Fernet (AES-128-CBC + HMAC-SHA256)
# before it reaches the dataset, so the dataset alone reveals nothing. The key is a Space secret; keep a copy
# elsewhere: without it the snapshots can't be read. Several comma-separated keys rotate: the first encrypts,
# all decrypt. Without a key, files are stored as before, and older plaintext snapshots stay readable.
_MAGIC = b"DMENC1\n"


class SnapshotKeyError(RuntimeError):
    """The dataset holds encrypted files this process can't decrypt (no key, or the wrong one)."""


def _fernet():
    keys = [k.strip() for k in os.getenv("DATA_ENCRYPTION_KEY", "").split(",") if k.strip()]
    if not keys:
        return None
    from cryptography.fernet import Fernet, MultiFernet

    return MultiFernet([Fernet(k.encode()) for k in keys])


def _seal(src: Path, out_dir: Path) -> str:
    """The file to upload for `src`: an encrypted copy when a key is set, else `src` itself."""
    f = _fernet()
    if f is None:
        return str(src)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / hashlib.sha256(str(src).encode()).hexdigest()
    dst.write_bytes(_MAGIC + f.encrypt(src.read_bytes()))
    return str(dst)


def _unseal(path: Path) -> bool:
    """Decrypt a downloaded file in place if it's encrypted; True if it was. Raises SnapshotKeyError."""
    with open(path, "rb") as fh:
        head = fh.read(len(_MAGIC))
    if head != _MAGIC:
        return False
    f = _fernet()
    if f is None:
        raise SnapshotKeyError("the dataset is encrypted but DATA_ENCRYPTION_KEY isn't set")
    from cryptography.fernet import InvalidToken

    try:
        path.write_bytes(f.decrypt(path.read_bytes()[len(_MAGIC):]))
    except InvalidToken:
        raise SnapshotKeyError("the dataset is encrypted with a different DATA_ENCRYPTION_KEY") from None
    return True


TOKEN_VARS = ("DOCUMIND_DATA_TOKEN", "HF_DATA_TOKEN")   # either name works


def repo() -> str | None:
    return os.getenv("HF_DATA_REPO") or None


def token() -> str | None:
    for name in TOKEN_VARS:
        if os.getenv(name, "").strip():
            return os.environ[name].strip()
    return None


def enabled() -> bool:
    return bool(repo() and token() and DATABASE_URL.startswith("sqlite:///"))


def status() -> dict:
    missing = [n for n, ok in (("HF_DATA_REPO", repo()), ("DOCUMIND_DATA_TOKEN", token()),
                               ("sqlite database", DATABASE_URL.startswith("sqlite:///"))) if not ok]
    # Which token names exist but are blank: tells "saved empty" apart from "not passed in".
    blank = [n for n in TOKEN_VARS if n in os.environ and not os.environ[n].strip()]
    return {"enabled": enabled(), "encrypted": _fernet() is not None, **({"missing": missing} if missing else {}),
            **({"present_but_empty": blank} if blank else {}), **STATUS}


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _api():
    from huggingface_hub import HfApi

    return HfApi(token=token())


def db_path() -> Path:
    return Path(DATABASE_URL.removeprefix("sqlite:///"))


def _local_files() -> dict[str, tuple]:
    files = {}
    for prefix, folder in _DIRS.items():
        root = Path(folder)
        if not root.exists():
            continue
        for p in root.iterdir():
            if p.is_file() and not p.name.startswith("."):
                st = p.stat()
                files[f"{prefix}/{p.name}"] = (st.st_size, st.st_mtime_ns)
    return files


def _db_snapshot(dst: Path) -> str | None:
    """Consistent copy of the live SQLite database, safe while it's in use. VACUUM INTO and not the backup API: a deleted
    row stays readable in the file's free pages, and the backup API copies those too."""
    src = db_path()
    if not src.exists():
        return None
    # Note: `with sqlite3.connect()` only commits; it doesn't close. Close explicitly, or every
    # snapshot leaks an open handle.
    s = sqlite3.connect(src)
    try:
        s.execute("VACUUM INTO ?", (str(dst),))
    finally:
        s.close()
    return hashlib.sha256(dst.read_bytes()).hexdigest()


def restore() -> bool:
    """Download the last saved state. Call before the database is first opened."""
    if not enabled():
        return False
    from huggingface_hub import snapshot_download

    try:
        files = _api().list_repo_files(repo(), repo_type="dataset")
        if DB_IN_REPO not in files:
            if any(f.split("/")[0] in _DIRS for f in files):
                # Documents without their database: something went wrong, and an older commit may hold the good copy.
                raise RuntimeError(f"{DB_IN_REPO} is missing while documents are there")
            logger.info("persistence: %s is empty, starting fresh", repo())
            STATUS["restored"] = f"empty dataset at {_now()}"
            return False
        with tempfile.TemporaryDirectory() as tmp:
            snapshot_download(repo(), repo_type="dataset", local_dir=tmp, token=token())
            # Decrypt first: if the key is missing or wrong, nothing local is replaced.
            # only hub metadata inside the download is skipped: the temp folder itself may sit under a ".cache" folder
            sealed = [_unseal(p) for p in Path(tmp).rglob("*") if p.is_file() and ".cache" not in p.relative_to(tmp).parts]
            plaintext = sealed.count(False)
            db_path().parent.mkdir(parents=True, exist_ok=True)
            # Close connections a module may have opened when it was imported: replacing the file under one gives
            # "disk I/O error" on every later use (this took the live app down on 11 Dec 2026).
            from models.database import engine

            engine.dispose()
            for side in ("-wal", "-shm"):                # a stale write-ahead log would be replayed onto the snapshot
                Path(str(db_path()) + side).unlink(missing_ok=True)
            shutil.copyfile(Path(tmp) / DB_IN_REPO, db_path())
            for prefix, folder in _DIRS.items():
                Path(folder).mkdir(parents=True, exist_ok=True)
                for p in (Path(tmp) / prefix).glob("*") if (Path(tmp) / prefix).exists() else []:
                    shutil.copyfile(p, Path(folder) / p.name)
        with _lock:
            _synced.clear()
            # Not the database: the first sync sends it again, so a copy made before deleted text was left out is replaced.
            _synced.update(_local_files())
        if _fernet() is not None and plaintext:
            # Snapshots made before encryption: upload everything again (encrypted); clear_history() drops the old commits.
            with _lock:
                _synced.clear()
        logger.info("persistence: restored %d files from %s", len(files), repo())
        STATUS["restored"] = f"{len(files)} files at {_now()}"
        return True
    except Exception as e:  # noqa: BLE001 — never block startup on the mirror
        logger.warning("persistence: restore failed (%s); starting with an empty disk", e)
        STATUS["last_error"] = f"restore: {type(e).__name__}: {str(e)[:200]}"
        # The dataset still holds the real data. Syncing this empty disk over it would destroy it, so don't.
        STATUS["sync_blocked"] = f"restore failed: {type(e).__name__}: {str(e)[:160]}"
        return False


def sync() -> int:
    """Commit what changed since the last sync. Returns the number of file operations."""
    global _old_versions
    if not enabled() or STATUS.get("sync_blocked"):
        return 0
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    with _lock, tempfile.TemporaryDirectory() as tmp:
        snap = Path(tmp) / DB_IN_REPO
        digest = _db_snapshot(snap)
        current = _local_files()
        sealed = Path(tmp) / "sealed"
        ops = []
        if digest and _synced.get(DB_IN_REPO) != ("sha", digest):
            ops.append(CommitOperationAdd(DB_IN_REPO, _seal(snap, sealed)))
        for path, stat in current.items():
            if _synced.get(path) != stat:
                prefix, name = path.split("/", 1)
                ops.append(CommitOperationAdd(path, _seal(Path(_DIRS[prefix]) / name, sealed)))
        for path in [p for p in _synced if p != DB_IN_REPO and p not in current]:
            ops.append(CommitOperationDelete(path))
        if not ops:
            return 0
        try:
            _api().create_commit(repo(), operations=ops, repo_type="dataset",
                                 commit_message=f"sync {len(ops)} change(s)")
        except Exception as e:  # noqa: BLE001
            logger.warning("persistence: sync failed (%s); will retry", e)
            STATUS["last_error"] = f"sync: {type(e).__name__}: {str(e)[:200]}"
            return 0
        _synced.clear()
        _synced.update(current)
        if digest:
            _synced[DB_IN_REPO] = ("sha", digest)
        STATUS["last_sync"] = f"{len(ops)} change(s) at {_now()}"
        _old_versions = True
    return len(ops)


def keeps_for() -> int | None:
    """How many days a document is kept, so the web app can say so; None where nothing is ever pruned (local runs)."""
    return RETENTION_DAYS if os.getenv("DOCUMIND_BACKGROUND", "1") != "0" else None


def prune(now: datetime.datetime | None = None) -> dict:
    """Delete visitors' documents and chats older than RETENTION_DAYS (demo documents are kept)."""
    from sqlalchemy import select

    from models.database import (
        ChatSession,
        ClientSettings,
        DocArtifact,
        Document,
        Feedback,
        Message,
        SessionLocal,
        ShareLink,
    )
    from services.access import SECOND_DOCUMENT
    from services.answer_cache import CachedAnswer
    from services.artifacts import delete_for_doc
    from services.demo import DEMO_CLIENT

    now = now or datetime.datetime.now(datetime.timezone.utc)
    cutoff = (now - datetime.timedelta(days=RETENTION_DAYS)).replace(tzinfo=None)
    db = SessionLocal()
    try:
        old_docs = db.query(Document).filter(Document.client_id != DEMO_CLIENT, Document.upload_date < cutoff).all()
        from models.database import Collection
        from services.collections import delete_collection

        old_ids = [d.id for d in old_docs]
        for d in old_docs:
            delete_document(db, d)
        db.flush()
        # Left by documents that were already gone: until January 2027 not every way to delete one reached these.
        known = select(Document.id)
        db.query(CachedAnswer).filter(CachedAnswer.doc_id.not_in(known)).delete(synchronize_session=False)
        for (doc_id,) in db.query(DocArtifact.doc_id).filter(DocArtifact.doc_id.not_in(known)).distinct().all():
            delete_for_doc(db, doc_id)
        for row in db.query(DocArtifact).filter(DocArtifact.kind.in_(SECOND_DOCUMENT)).all():
            other = json.loads(row.params or "{}").get(SECOND_DOCUMENT[row.kind])
            if other and db.query(Document.id).filter(Document.id == other).first() is None:
                db.delete(row)                       # a comparison quoting a document that is gone
        _sweep_files({doc_id for (doc_id,) in db.query(Document.id)})
        # 2.1 collections: names and lists only, kept as long as they're used, like chats
        for c in db.query(Collection).filter(Collection.client_id != DEMO_CLIENT, Collection.updated_at < cutoff).all():
            delete_collection(db, c)               # with its members, invite links and comments (2.3)
        # 2.1 notebook: pins untouched for the same week go, like chats
        from models.database import Pin

        db.query(Pin).filter(Pin.updated_at < cutoff).delete()
        old_sessions = db.query(ChatSession).filter(ChatSession.updated_at < cutoff).all()
        for s in old_sessions:
            db.query(Message).filter(Message.session_id == s.id).delete()
            db.query(ShareLink).filter(ShareLink.session_id == s.id).delete()
            # Ratings stay for quality stats; the user's own words go with the chat.
            db.query(Feedback).filter(Feedback.session_id == s.id).update({Feedback.comment: None})
            db.delete(s)
        db.flush()
        # answers that were finished after their conversation had been deleted
        db.query(Message).filter(Message.session_id.not_in(select(ChatSession.id))).delete(synchronize_session=False)
        # a visitor's answer settings expire with the rest of their data
        settings = db.query(ClientSettings).filter(ClientSettings.updated_at < cutoff).delete()
        db.commit()
    finally:
        db.close()
    for doc_id in old_ids:
        delete_files(doc_id)
    return {"documents": len(old_docs), "sessions": len(old_sessions), "settings": settings}


def delete_document(db, doc) -> None:
    """Everything the database keeps about one document. Every way to delete one goes through here (a single delete, all
    of them, the account, the 7-day clean-up); the caller commits and then calls delete_files()."""
    from services import artifacts, collections, versions
    from services.answer_cache import CachedAnswer

    artifacts.delete_for_doc(db, doc.id)
    db.query(CachedAnswer).filter(CachedAnswer.doc_id == doc.id).delete(synchronize_session=False)
    collections.forget_document(db, doc.id)          # out of every collection, with the comments on it
    versions.forget(db, doc.id)                      # and its version chain (the versions either side are joined)
    db.delete(doc)


def chats_about(db, doc_id: str, owner: str | None) -> list[str]:
    """This person's conversations about one document only. Those across several documents stay."""
    from models.database import ChatSession

    rows = db.query(ChatSession.id, ChatSession.document_id, ChatSession.sources).filter(ChatSession.client_id == owner)
    return [i for i, one, several in rows
            if one == doc_id or (several or "").startswith("[") and json.loads(several) == [doc_id]]


def delete_chats(db, session_ids: list[str]) -> None:
    """Conversations with their messages, votes and share links. The caller commits."""
    from models.database import ChatSession, Feedback, Message, ShareLink

    for model in (ShareLink, Feedback, Message):
        db.query(model).filter(model.session_id.in_(session_ids)).delete(synchronize_session=False)
    db.query(ChatSession).filter(ChatSession.id.in_(session_ids)).delete(synchronize_session=False)


def _sweep_files(known: set[str]) -> None:
    """Files whose document is gone: a stop between deleting the row and the files, or a job that finished too late.
    Only where the mirror runs: there these folders hold nothing else, while on a developer's machine another database may
    own them. An upload is on the disk a moment before its row, so the last hour is left alone."""
    if not enabled() or STATUS.get("sync_blocked"):
        return
    for folder in _DIRS.values():
        for p in Path(folder).glob("*-*") if Path(folder).exists() else []:
            try:
                doc_id = str(uuid.UUID(p.name[:36]))
            except ValueError:
                continue                                 # not named after a document
            if doc_id not in known and time.time() - p.stat().st_mtime > 3600:
                p.unlink(missing_ok=True)


def delete_files(doc_id: str) -> None:
    """Its upload, index and generated files, and the index held in memory."""
    for ext in ("pdf", "docx", "txt"):
        Path(UPLOAD_DIR, f"{doc_id}.{ext}").unlink(missing_ok=True)
    for suffix in (".index", "_meta.json"):
        Path(INDEX_DIR, f"{doc_id}{suffix}").unlink(missing_ok=True)
    from services import index_cache

    index_cache.forget(doc_id)
    # Artifact files are named "<doc_id>__<kind>__<artifact_id>.<ext>" (services/artifacts.py).
    for p in Path(ARTIFACT_DIR).glob(f"{doc_id}__*") if Path(ARTIFACT_DIR).exists() else []:
        p.unlink(missing_ok=True)


def clear_history() -> bool:
    """Collapse the dataset's history to one commit, so what somebody deleted isn't kept in the old ones. Does nothing when
    nothing was committed since the last time, and runs at most every HISTORY_SECONDS."""
    global _old_versions, _last_cleared
    # After a failed restore the history may hold the only good copy.
    if not _old_versions or not enabled() or STATUS.get("sync_blocked"):
        return False
    if _last_cleared is not None and time.monotonic() - _last_cleared < HISTORY_SECONDS:
        return False
    _last_cleared = time.monotonic()                 # also when it fails: the next try is in a while, not in a minute
    try:
        _api().super_squash_history(repo(), repo_type="dataset", commit_message="retention: squash history")
    except Exception as e:  # noqa: BLE001
        logger.warning("persistence: squash failed (%s)", e)
        STATUS["last_error"] = f"history: {type(e).__name__}: {str(e)[:200]}"
        return False
    _old_versions = False
    STATUS["history_cleared"] = _now()
    if (STATUS.get("last_error") or "").startswith("history:"):
        STATUS["last_error"] = None
    return True


def recover_interrupted() -> int:
    """
    After a restart: work that was running died with the old process. Jobs in the queue (R5) are queued again
    and resume; documents and artifacts without a job (started by older code) can't finish and are marked
    failed. Returns how many documents were marked failed.
    """
    from models.database import DocArtifact, Document, SessionLocal
    from services import queue
    from services.demo import DEMO_CLIENT

    counts = queue.recover()
    live = queue.active_refs()
    db = SessionLocal()
    try:
        stuck = db.query(Document).filter(Document.status == "processing", Document.client_id != DEMO_CLIENT).all()
        failed = [d for d in stuck if d.id not in live]
        for d in failed:
            d.status = "failed"
        jobs = db.query(DocArtifact).filter(DocArtifact.status.in_(("queued", "running"))).all()
        for a in jobs:
            if a.id in live:
                a.status = "queued"                      # it runs again from the start
            else:
                a.status, a.error = "failed", "interrupted by a restart; request it again"
        db.commit()
        logger.info("restart recovery: %s; %d documents failed", counts, len(failed))
        return len(failed)
    finally:
        db.close()