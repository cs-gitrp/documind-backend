"""
Keep the demo's data across restarts by mirroring it to a private Hugging Face dataset.

The free Space's disk is wiped on every restart and redeploy. With HF_DATA_REPO and
HF_DATA_TOKEN set, the app:

* restore():  at startup, downloads the database, uploads and indexes from the dataset
* sync():     about once a minute, commits only what changed (a consistent SQLite
              snapshot plus new/removed files); nothing is sent when nothing changed
* prune():    deletes visitors' documents and chats older than RETENTION_DAYS (7), then
              squashes the dataset's git history so deleted files are really gone
              (a deleted file otherwise stays reachable in history)

The shared demo documents are never pruned. Without the env vars every function is a
no-op, so local development and tests are unaffected.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
from pathlib import Path

from config import ARTIFACT_DIR, DATABASE_URL, INDEX_DIR, UPLOAD_DIR

logger = logging.getLogger(__name__)

RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "7"))
DB_IN_REPO = "documind.db"
_DIRS = {"uploads": UPLOAD_DIR, "indexes": INDEX_DIR, "artifacts": ARTIFACT_DIR}
_lock = threading.Lock()
_synced: dict[str, tuple] = {}       # path in repo -> (size, mtime_ns) or ("sha", digest) at the last sync
# Reported by /health so the mirror can be checked without reading logs (no secrets in here).
STATUS: dict = {"restored": None, "last_sync": None, "last_error": None}
_squash_after_sync = False           # plaintext copies were replaced by encrypted ones: drop them from history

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
    """Consistent copy of the live SQLite database (backup API, safe while it's in use)."""
    src = db_path()
    if not src.exists():
        return None
    # Note: `with sqlite3.connect()` only commits; it doesn't close. Close explicitly, or every
    # snapshot leaks two open handles.
    s, d = sqlite3.connect(src), sqlite3.connect(dst)
    try:
        s.backup(d)
    finally:
        d.close()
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
            _synced.update(_local_files())
            with tempfile.TemporaryDirectory() as tmp:
                digest = _db_snapshot(Path(tmp) / "db")
            _synced[DB_IN_REPO] = ("sha", digest)
        if _fernet() is not None and plaintext:
            # Snapshots made before encryption: upload everything again (encrypted), then squash the old commits.
            global _squash_after_sync
            with _lock:
                _synced.clear()
            _squash_after_sync = True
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
    global _squash_after_sync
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
    if _squash_after_sync:
        _squash_after_sync = False
        squash_history()                                  # the plaintext copies were only in older commits
    return len(ops)


def keeps_for() -> int | None:
    """How many days a document is kept, so the web app can say so; None where nothing is ever pruned (local runs)."""
    return RETENTION_DAYS if os.getenv("DOCUMIND_BACKGROUND", "1") != "0" else None


def prune(now: datetime.datetime | None = None) -> dict:
    """Delete visitors' documents and chats older than RETENTION_DAYS (demo documents are kept)."""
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
    from services.demo import DEMO_CLIENT

    now = now or datetime.datetime.now(datetime.timezone.utc)
    cutoff = (now - datetime.timedelta(days=RETENTION_DAYS)).replace(tzinfo=None)
    db = SessionLocal()
    try:
        old_docs = db.query(Document).filter(Document.client_id != DEMO_CLIENT, Document.upload_date < cutoff).all()
        from models.database import Collection
        from services.collections import delete_collection, forget_document

        for d in old_docs:
            delete_files(d.id)
            db.query(DocArtifact).filter(DocArtifact.doc_id == d.id).delete()
            forget_document(db, d.id)              # out of every collection, with the comments on it
            db.delete(d)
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
        # a visitor's answer settings expire with the rest of their data
        settings = db.query(ClientSettings).filter(ClientSettings.updated_at < cutoff).delete()
        db.commit()
    finally:
        db.close()
    return {"documents": len(old_docs), "sessions": len(old_sessions), "settings": settings}


def delete_files(doc_id: str) -> None:
    for ext in ("pdf", "docx", "txt"):
        Path(UPLOAD_DIR, f"{doc_id}.{ext}").unlink(missing_ok=True)
    for suffix in (".index", "_meta.json"):
        Path(INDEX_DIR, f"{doc_id}{suffix}").unlink(missing_ok=True)
    from services import index_cache

    index_cache.forget(doc_id)
    # Artifact files are named "<doc_id>__<kind>__<artifact_id>.<ext>" (services/artifacts.py).
    for p in Path(ARTIFACT_DIR).glob(f"{doc_id}__*") if Path(ARTIFACT_DIR).exists() else []:
        p.unlink(missing_ok=True)


def squash_history() -> None:
    """Collapse the dataset's history to one commit so pruned files aren't kept in old commits."""
    if not enabled():
        return
    try:
        _api().super_squash_history(repo(), repo_type="dataset", commit_message="retention: squash history")
    except Exception as e:  # noqa: BLE001
        logger.warning("persistence: squash failed (%s)", e)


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