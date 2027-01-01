"""Deleted means gone: from the disk, the database and every version the backup still holds (services/persistence.py).

One document carries a secret word everywhere a document leaves traces. After each way of deleting it, the word is looked
for byte by byte, also inside the database file (SQLite only marks deleted rows as free space) and in the backup's history."""

import datetime
import json
import os
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config import ARTIFACT_DIR, INDEX_DIR, UPLOAD_DIR
from main import app
from models.database import (
    ChatSession,
    Collection,
    CollectionDocument,
    Comment,
    DocArtifact,
    Document,
    Message,
    SessionLocal,
    engine,
    init_db,
)
from services import accounts, persistence
from services.answer_cache import CachedAnswer

pytestmark = pytest.mark.skipif(not os.environ["DATABASE_URL"].startswith("sqlite"),
                                reason="dataset snapshots copy the SQLite file; off on other databases by design")
client = TestClient(app)


class Dataset:
    """Keeps every commit's files, as the real dataset does until its history is squashed."""

    def __init__(self):
        self.versions: list[dict[str, bytes]] = [{}]
        self.broken = False

    def create_commit(self, repo_id, operations, repo_type, commit_message):
        files = dict(self.versions[-1])
        for o in operations:
            if type(o).__name__ == "CommitOperationAdd":
                files[o.path_in_repo] = Path(o.path_or_fileobj).read_bytes()
            else:
                files.pop(o.path_in_repo, None)
        self.versions.append(files)

    def super_squash_history(self, *a, **k):
        if self.broken:
            raise RuntimeError("503 from the hub")
        self.versions = self.versions[-1:]

    def holds(self, word: str) -> list[str]:
        return sorted({path for files in self.versions for path, data in files.items() if word.encode() in data})


@pytest.fixture
def dataset(monkeypatch):
    fake = Dataset()
    monkeypatch.setenv("HF_DATA_REPO", "me/data")
    monkeypatch.setenv("HF_DATA_TOKEN", "t")
    monkeypatch.setenv("API_AUTH_SECRET", "test-secret-" + "x" * 40)
    monkeypatch.setattr(persistence, "_api", lambda: fake)
    monkeypatch.setattr(persistence, "STATUS", {"restored": None, "last_sync": None, "last_error": None})
    monkeypatch.setattr(persistence, "_old_versions", True)
    monkeypatch.setattr(persistence, "_last_cleared", None)
    persistence._synced.clear()
    init_db()
    return fake


def _plant(owner: str, word: str, age_days: int = 0) -> tuple[str, str]:
    """A document with the word in its file, index, summary, generated views, saved answers and a comment; and a chat."""
    doc, chat = str(uuid.uuid4()), str(uuid.uuid4())
    for folder, name in ((UPLOAD_DIR, f"{doc}.txt"), (INDEX_DIR, f"{doc}_meta.json"), (INDEX_DIR, f"{doc}.index"),
                         (ARTIFACT_DIR, f"{doc}__page__1.html")):
        Path(folder).mkdir(parents=True, exist_ok=True)
        Path(folder, name).write_text(f"text with {word}")
    db = SessionLocal()
    try:
        shared = Collection(id=str(uuid.uuid4()), client_id=f"colleague-{uuid.uuid4()}", name="Shared")
        db.add_all([
            Document(id=doc, filename="notes.txt", file_type="txt", status="indexed", client_id=owner, summary=f"about {word}",
                     upload_date=datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=age_days)),
            DocArtifact(doc_id=doc, kind="brief", params_hash="h", status="ready", payload=f'{{"point": "{word}"}}',
                        file_path=str(Path(ARTIFACT_DIR, f"{doc}__page__1.html")), client_id=owner),
            CachedAnswer(doc_id=doc, key="k", signature="s", question=f"what is {word}?", embedding="[]", answer=word, sources="[]"),
            shared, CollectionDocument(collection_id=shared.id, document_id=doc),
            Comment(collection_id=shared.id, doc_id=doc, quote=word, body="agreed", client_id=owner, author="A"),
        ])
        db.add(ChatSession(id=chat, title=f"on {word}", document_id=doc, client_id=owner))
        db.add(Message(session_id=chat, role="assistant", content=f"It says {word}"))
        db.commit()
    finally:
        db.close()
    return doc, chat


def _in_database_file(word: str) -> bool:
    """Byte by byte in the live file, free space included, once the write-ahead log is folded into it."""
    with engine.connect() as c:
        c.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)")
    return word.encode() in persistence.db_path().read_bytes()


def _on_disk(word: str) -> list[str]:
    return [p.name for folder in (UPLOAD_DIR, INDEX_DIR, ARTIFACT_DIR) for p in Path(folder).glob("*")
            if p.is_file() and word.encode() in p.read_bytes()]


def _chat_gone(owner: dict, chat: str) -> None:
    assert client.delete(f"/api/chat/sessions/{chat}", headers=owner).status_code == 200


def _one(owner, doc, chat):                               # its conversations go with it, as the library's question says
    assert client.delete(f"/api/documents/{doc}", headers=owner).status_code == 200


def _all_documents(owner, doc, chat):
    assert client.delete("/api/settings/storage", headers=owner).status_code == 200
    _chat_gone(owner, chat)


def _too_old(owner, doc, chat):
    persistence.prune()
    _chat_gone(owner, chat)


def _account(owner, doc, chat):
    assert client.delete("/api/account", headers=owner).status_code == 200


@pytest.mark.parametrize("way", [_one, _all_documents, _too_old, _account])
def test_every_way_to_delete_leaves_nothing_behind(dataset, way):
    word = f"zanzibarite{uuid.uuid4().hex}"
    me, headers = str(uuid.uuid4()), {}
    headers = {"X-Client-Id": me}
    if way is _account:
        sub = f"github:{uuid.uuid4().int % 10**8}"
        me, headers = accounts.account_key(sub), {"Authorization": f"Bearer {accounts.mint_token(sub)}"}
    doc, chat = _plant(me, word, age_days=8 if way is _too_old else 0)
    persistence.sync()
    assert len(dataset.holds(word)) == 5                  # it was there: file, index, its text, a page, the database

    way(headers, doc, chat)
    assert _on_disk(word) == [] and not _in_database_file(word)
    persistence.sync()
    persistence.clear_history()
    assert dataset.holds(word) == []


def test_what_earlier_deletions_left_behind_is_swept_up(dataset):
    word = f"zanzibarite{uuid.uuid4().hex}"
    me = str(uuid.uuid4())
    doc, chat = _plant(me, word)
    db = SessionLocal()
    try:                                                  # as "delete all documents" did it until January 2027
        db.query(Document).filter(Document.id == doc).delete()
        db.commit()
    finally:
        db.close()
    Path(ARTIFACT_DIR, f"{doc}__page__1.html").touch()
    persistence.prune()
    db = SessionLocal()
    try:
        assert db.query(CachedAnswer).filter(CachedAnswer.doc_id == doc).count() == 0
        assert db.query(DocArtifact).filter(DocArtifact.doc_id == doc).count() == 0
        assert not Path(ARTIFACT_DIR, f"{doc}__page__1.html").exists()
    finally:
        db.close()


def test_deleted_while_it_is_still_being_read(dataset, monkeypatch):
    """The job finishes after the deletion and has just written the text back."""
    from types import SimpleNamespace

    from routers import documents

    word, me = f"zanzibarite{uuid.uuid4().hex}", str(uuid.uuid4())

    def reads_slowly(doc_id, *_a, **_k):
        assert client.delete(f"/api/documents/{doc_id}", headers={"X-Client-Id": me}).status_code == 200
        path = Path(INDEX_DIR, f"{doc_id}_meta.json")
        path.write_text(word)
        return {"page_count": 1, "chunk_count": 1, "index_path": str(path), "summary": word, "total_chunks": 1}

    monkeypatch.setattr(documents, "run_ingestion", lambda _p, _t, doc_id, *a, **k: reads_slowly(doc_id))
    monkeypatch.setattr(documents.page_vision, "enrich", reads_slowly)
    for job in (documents._ingest_job, documents._vision_job):
        doc, _ = _plant(me, word)
        job(SimpleNamespace(ref=doc, payload=f'{{"path": "{doc}.txt", "ext": "txt"}}'))
        assert _on_disk(word) == []


def test_deleted_while_something_is_being_made_from_it(dataset):
    from services import jobs

    word, me = f"zanzibarite{uuid.uuid4().hex}", str(uuid.uuid4())
    doc, _ = _plant(me, word)
    db = SessionLocal()
    artifact = db.query(DocArtifact.id).filter(DocArtifact.doc_id == doc).scalar()
    db.close()

    def build(_report):
        assert client.delete(f"/api/documents/{doc}", headers={"X-Client-Id": me}).status_code == 200
        path = Path(ARTIFACT_DIR, f"{doc}__audio__2.wav")
        path.write_text(word)
        return jobs.BuildOutput(payload={}, file_path=str(path))

    jobs.run(artifact, build)
    assert _on_disk(word) == []


def test_files_without_a_document_go_but_only_on_the_live_server(dataset, monkeypatch):
    doc, _ = _plant(str(uuid.uuid4()), "kept")
    gone = str(uuid.uuid4())
    orphan, fresh = Path(UPLOAD_DIR, f"{gone}.pdf"), Path(INDEX_DIR, f"{uuid.uuid4()}_meta.json")
    other, known = Path(UPLOAD_DIR, "read-me-first.txt"), Path(UPLOAD_DIR, f"{doc}.txt")
    for p in (orphan, fresh, other):
        p.write_text("x")
    for p in (orphan, other, known):
        os.utime(p, (1, 1))
    try:
        monkeypatch.setenv("HF_DATA_REPO", "")            # a developer's machine: another database may own them
        persistence.prune()
        assert orphan.exists()
        monkeypatch.setenv("HF_DATA_REPO", "me/data")
        persistence.prune()
        assert not orphan.exists() and fresh.exists() and other.exists() and known.exists()
    finally:
        for p in (orphan, fresh, other):
            p.unlink(missing_ok=True)


def test_old_versions_go_soon_but_not_after_every_change(dataset, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(persistence.time, "monotonic", lambda: now[0])
    note = Path(UPLOAD_DIR, f"{uuid.uuid4()}.txt")
    note.write_text("one")
    persistence.sync()
    assert persistence.clear_history() is True            # the first time at once: an earlier process may have left some
    assert len(dataset.versions) == 1
    assert persistence.clear_history() is False           # nothing new since

    note.unlink()
    persistence.sync()
    assert persistence.clear_history() is False and len(dataset.versions) == 2
    now[0] += persistence.HISTORY_SECONDS
    assert persistence.clear_history() is True and len(dataset.versions) == 1


def test_a_failed_clear_is_reported_and_tried_again(dataset, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(persistence.time, "monotonic", lambda: now[0])
    dataset.broken = True
    assert persistence.clear_history() is False
    assert persistence.status()["last_error"].startswith("history:")   # /health says so, and the monitor reads it
    dataset.broken = False
    assert persistence.clear_history() is False           # not every minute
    now[0] += persistence.HISTORY_SECONDS
    assert persistence.clear_history() is True
    assert persistence.status()["last_error"] is None


def test_history_is_kept_while_the_restore_failed(dataset):
    persistence.STATUS["sync_blocked"] = "restore failed"  # the dataset may be the only good copy: leave it alone
    dataset.versions = [{"a": b"1"}, {"a": b"2"}]
    assert persistence.clear_history() is False and len(dataset.versions) == 2


def test_one_failing_step_does_not_stop_the_others(monkeypatch):
    import main

    done = []

    def broken():
        raise OSError("disk full")

    monkeypatch.setattr(persistence, "STATUS", {"restored": None, "last_sync": None, "last_error": None})
    assert main._run_steps([broken, lambda: done.append("next")]) == [broken]      # told, so that it is tried again soon
    assert done == ["next"] and "disk full" in persistence.STATUS["last_error"]
    main._run_steps([lambda: None])
    assert persistence.STATUS["last_error"] is None


# ── What a review found on 1 January 2027 ──

def _add(*rows) -> None:
    db = SessionLocal()
    try:
        db.add_all(rows)
        db.commit()
    finally:
        db.close()


def _count(model, *where) -> int:
    db = SessionLocal()
    try:
        return db.query(model).filter(*where).count()
    finally:
        db.close()


def test_only_the_conversations_about_that_document_go_with_it(dataset):
    me, other = str(uuid.uuid4()), str(uuid.uuid4())
    doc, second = _plant(me, "x")[0], _plant(me, "y")[0]
    about = ChatSession(id=str(uuid.uuid4()), client_id=me, title="new screen", sources=json.dumps([doc]))
    both = ChatSession(id=str(uuid.uuid4()), client_id=me, title="two", sources=json.dumps([doc, second]))
    everything = ChatSession(id=str(uuid.uuid4()), client_id=me, title="library", sources="all")
    theirs = ChatSession(id=str(uuid.uuid4()), client_id=other, title="a colleague's", document_id=doc)
    ids = {n: c.id for n, c in (("about", about), ("both", both), ("everything", everything), ("theirs", theirs))}
    _add(about, both, everything, theirs)
    assert client.delete(f"/api/documents/{doc}", headers={"X-Client-Id": me}).status_code == 200
    left = {n for n, i in ids.items() if _count(ChatSession, ChatSession.id == i)}
    assert left == {"both", "everything", "theirs"}
    assert _count(ChatSession, ChatSession.document_id == doc, ChatSession.client_id == me) == 0
    assert _count(ChatSession, ChatSession.document_id == second) == 1


@pytest.mark.parametrize("kind, key", [("compare", "with"), ("changes", "against")])
def test_a_comparison_goes_with_either_document(dataset, kind, key):
    me = str(uuid.uuid4())
    kept, gone, earlier = _plant(me, "x")[0], _plant(me, "y")[0], str(uuid.uuid4())
    quoting = [DocArtifact(id=str(uuid.uuid4()), doc_id=kept, kind=kind, params_hash=i, params=json.dumps({key: i}), client_id=me)
               for i in (gone, earlier)]
    ids = [a.id for a in quoting]
    _add(*quoting)
    assert client.delete(f"/api/documents/{gone}", headers={"X-Client-Id": me}).status_code == 200
    assert _count(DocArtifact, DocArtifact.id == ids[0]) == 0
    persistence.prune()                                   # and one whose other document went before this was so
    assert _count(DocArtifact, DocArtifact.id == ids[1]) == 0
    assert _count(DocArtifact, DocArtifact.doc_id == kept) == 1


def test_an_answer_finished_after_its_chat_was_deleted_is_not_kept(dataset):
    from routers.chat import _save_assistant_message

    gone = str(uuid.uuid4())
    _save_assistant_message(gone, "late", [])
    assert _count(Message, Message.session_id == gone) == 0
    _add(Message(session_id=gone, role="assistant", content="from before"))
    persistence.prune()
    assert _count(Message, Message.session_id == gone) == 0


def test_an_account_with_comments_on_its_own_collection_can_be_deleted(dataset):
    sub = f"github:{uuid.uuid4().int % 10**8}"
    me, mine = accounts.account_key(sub), str(uuid.uuid4())
    _add(Collection(id=mine, client_id=me, name="Mine"), Comment(collection_id=mine, body="a note", client_id=me, author="A"))
    r = client.delete("/api/account", headers={"Authorization": f"Bearer {accounts.mint_token(sub)}"})
    assert r.status_code == 200 and _count(Comment, Comment.collection_id == mine) == 0


def test_deleting_all_documents_needs_to_know_whose(dataset):
    doc = str(uuid.uuid4())
    _add(Document(id=doc, filename="nobody's.txt", file_type="txt", status="indexed", client_id=None))
    assert client.delete("/api/settings/storage").status_code == 400
    assert _count(Document, Document.id == doc) == 1


def test_cleaning_up_several_versions_leaves_no_link_to_a_deleted_one(dataset):
    me, a, b, c = str(uuid.uuid4()), *(str(uuid.uuid4()) for _ in range(3))
    old = datetime.datetime(2020, 1, 1)
    now = datetime.datetime.now(datetime.timezone.utc)
    _add(*(Document(id=i, filename="v.txt", file_type="txt", status="indexed", client_id=me, previous_id=p, upload_date=d)
           for i, p, d in ((a, None, old), (b, a, old), (c, b, now))))
    persistence.prune()
    db = SessionLocal()
    try:
        assert db.get(Document, c).previous_id is None and db.get(Document, a) is None and db.get(Document, b) is None
    finally:
        db.close()


def _restored_from(dataset, files: dict[str, bytes], monkeypatch) -> bool:
    import huggingface_hub

    dataset.versions = [files]
    dataset.list_repo_files = lambda repo_id, repo_type: list(dataset.versions[-1])

    def download(repo_id, repo_type, local_dir, token):
        for name, data in dataset.versions[-1].items():
            Path(local_dir, name).parent.mkdir(parents=True, exist_ok=True)
            Path(local_dir, name).write_bytes(data)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    return persistence.restore()


def test_a_copy_from_before_this_is_replaced_after_the_first_restart(dataset, monkeypatch):
    persistence.sync()
    assert _restored_from(dataset, dict(dataset.versions[-1]), monkeypatch) is True
    assert persistence.sync() == 1                        # the database goes up once more, without its free space


def test_documents_without_their_database_stop_the_mirror(dataset, monkeypatch):
    """An older commit may hold the only good copy: don't write over it and don't clear the history."""
    assert _restored_from(dataset, {".gitattributes": b"", f"uploads/{uuid.uuid4()}.txt": b"x"}, monkeypatch) is False
    assert "missing" in persistence.status()["sync_blocked"]
    assert persistence.sync() == 0 and persistence.clear_history() is False


def test_a_new_dataset_just_starts_empty(dataset, monkeypatch):
    assert _restored_from(dataset, {".gitattributes": b""}, monkeypatch) is False
    assert persistence.status().get("sync_blocked") is None
