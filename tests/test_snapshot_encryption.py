"""Dataset snapshots are encrypted with DATA_ENCRYPTION_KEY (services/persistence.py)."""

from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import text

from config import UPLOAD_DIR
from models.database import engine, init_db
from services import persistence

SECRET = b"Quarterly revenue was 48.2 million dollars."


def _restore() -> bool:
    """restore() at startup, with a connection already in the pool, as a module that touches the database on import
    leaves one. The database must work afterwards."""
    with engine.connect() as conn:
        conn.execute(text("SELECT count(*) FROM documents"))
    assert engine.pool.checkedin() > 0
    ok = persistence.restore()
    with engine.connect() as conn:
        conn.execute(text("SELECT count(*) FROM documents"))
    return ok


class FakeDataset:
    """Stores what a commit uploads, byte for byte, and hands it back on download."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.squashed = 0

    def create_commit(self, repo_id, operations, repo_type, commit_message):
        for o in operations:
            if type(o).__name__ == "CommitOperationAdd":
                self.files[o.path_in_repo] = Path(o.path_or_fileobj).read_bytes()
            else:
                self.files.pop(o.path_in_repo, None)

    def list_repo_files(self, repo_id, repo_type):
        return list(self.files)

    def super_squash_history(self, *a, **k):
        self.squashed += 1

    def download(self, repo_id, repo_type, local_dir, token):
        for path, data in self.files.items():
            target = Path(local_dir) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


@pytest.fixture
def dataset(monkeypatch, tmp_path):
    fake = FakeDataset()
    monkeypatch.setenv("HF_DATA_REPO", "me/data")
    monkeypatch.setenv("HF_DATA_TOKEN", "t")
    monkeypatch.setattr(persistence, "_api", lambda: fake)
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake.download)
    monkeypatch.setattr(persistence, "STATUS", {"restored": None, "last_sync": None, "last_error": None})
    monkeypatch.setattr(persistence, "_old_versions", True)
    monkeypatch.setattr(persistence, "_last_cleared", None)
    persistence._synced.clear()
    init_db()
    (Path(UPLOAD_DIR) / "secret-note.txt").write_bytes(SECRET)
    yield fake
    (Path(UPLOAD_DIR) / "secret-note.txt").unlink(missing_ok=True)


def test_what_leaves_the_server_is_encrypted_and_comes_back_intact(dataset, monkeypatch):
    key = Fernet.generate_key().decode()
    monkeypatch.setenv("DATA_ENCRYPTION_KEY", key)
    assert persistence.sync() > 0
    stored = dataset.files["uploads/secret-note.txt"]
    assert stored.startswith(b"DMENC1\n") and b"48.2" not in stored
    assert dataset.files["documind.db"].startswith(b"DMENC1\n") and b"SQLite format" not in dataset.files["documind.db"]
    assert persistence.status()["encrypted"] is True

    (Path(UPLOAD_DIR) / "secret-note.txt").unlink()        # a new container: empty disk, restore from the dataset
    assert _restore() is True
    assert (Path(UPLOAD_DIR) / "secret-note.txt").read_bytes() == SECRET


def test_without_the_key_an_encrypted_dataset_is_left_untouched(dataset, monkeypatch):
    monkeypatch.setenv("DATA_ENCRYPTION_KEY", Fernet.generate_key().decode())
    persistence.sync()
    before = dict(dataset.files)
    monkeypatch.delenv("DATA_ENCRYPTION_KEY")
    assert _restore() is False
    assert "isn't set" in persistence.status()["sync_blocked"]
    (Path(UPLOAD_DIR) / "another.txt").write_text("new")
    try:
        assert persistence.sync() == 0                      # never overwrite the real snapshot with an empty disk
    finally:
        (Path(UPLOAD_DIR) / "another.txt").unlink()
    assert dataset.files == before


def test_the_wrong_key_is_refused_the_same_way(dataset, monkeypatch):
    monkeypatch.setenv("DATA_ENCRYPTION_KEY", Fernet.generate_key().decode())
    persistence.sync()
    monkeypatch.setenv("DATA_ENCRYPTION_KEY", Fernet.generate_key().decode())
    assert _restore() is False
    assert "different DATA_ENCRYPTION_KEY" in persistence.status()["sync_blocked"]


def test_a_plaintext_dataset_restores_then_is_rewritten_encrypted_and_squashed(dataset, monkeypatch):
    persistence.sync()                                      # no key yet: plaintext, as the live dataset is today
    assert dataset.files["uploads/secret-note.txt"] == SECRET
    monkeypatch.setenv("DATA_ENCRYPTION_KEY", Fernet.generate_key().decode())
    assert _restore() is True                    # old snapshots stay readable
    assert persistence.sync() > 0                           # everything goes up again, encrypted
    assert all(v.startswith(b"DMENC1\n") for v in dataset.files.values())
    assert persistence.clear_history() is True and dataset.squashed == 1    # the plaintext commits leave the history


def test_keys_rotate_new_first_old_still_reads(dataset, monkeypatch):
    old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
    monkeypatch.setenv("DATA_ENCRYPTION_KEY", old)
    persistence.sync()
    monkeypatch.setenv("DATA_ENCRYPTION_KEY", f"{new},{old}")
    (Path(UPLOAD_DIR) / "secret-note.txt").unlink()
    assert _restore() is True
    assert (Path(UPLOAD_DIR) / "secret-note.txt").read_bytes() == SECRET


def test_loading_the_app_opens_no_database():
    import subprocess
    import sys

    code = ("import main; from models.database import engine; "
            "assert engine.pool.checkedin() + engine.pool.checkedout() == 0, 'a module touched the database on import'")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]


def test_restore_works_when_the_temp_folder_sits_under_a_cache_folder(dataset, monkeypatch, tmp_path):
    """29 Dec 2026: with TEMP under E:/chandan/.cache, every downloaded file was skipped as hub metadata, so the
    database stayed encrypted and SQLite said "file is not a database"."""
    import tempfile

    cache = tmp_path / ".cache" / "tmp"
    cache.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "tempdir", str(cache))
    monkeypatch.setenv("DATA_ENCRYPTION_KEY", Fernet.generate_key().decode())
    assert persistence.sync() > 0
    assert _restore() is True
