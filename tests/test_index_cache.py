"""A whole-library search: indexes kept in memory, and which passages the reranker reads."""

import json
import os

import faiss
import numpy as np
import pytest

from services import date_passages, index_cache, library_search


@pytest.fixture
def made(tmp_path):
    def make(doc_id, chunks):
        index = faiss.IndexFlatL2(4)
        index.add(np.eye(4, dtype=np.float32)[[i % 4 for i in range(len(chunks))]])
        paths = str(tmp_path / f"{doc_id}.index"), str(tmp_path / f"{doc_id}_meta.json")
        faiss.write_index(index, paths[0])
        with open(paths[1], "w", encoding="utf-8") as f:
            json.dump({"chunks": chunks, "pages": [1] * len(chunks)}, f)
        return paths

    index_cache._kept.clear()
    yield make
    index_cache._kept.clear()


def test_an_index_is_read_once_and_again_when_it_changes(made):
    paths = made("a", ["one"])
    _, first = index_cache.load(*paths)
    assert index_cache.load(*paths)[1] is first
    made("a", ["one", "two"])                                  # indexed again
    assert index_cache.load(*paths)[1]["chunks"] == ["one", "two"]


def test_a_deleted_document_is_gone_from_memory(made):
    paths = made("a", ["secret"])
    index_cache.load(*paths)
    index_cache.forget("a")
    assert not index_cache._kept
    index_cache.load(*paths)
    os.remove(paths[0])                                        # deleted without saying so
    with pytest.raises(FileNotFoundError):
        index_cache.load(*paths)
    assert not index_cache._kept


def test_it_stays_small(made, monkeypatch):
    monkeypatch.setattr(index_cache, "MAX_CHUNKS", 5)
    for d in "abc":
        index_cache.load(*made(d, ["x", "y"]))
    assert [os.path.basename(k) for k in index_cache._kept] == ["b.index", "c.index"]


def test_it_is_not_kept_for_long(made, monkeypatch):
    index_cache.load(*made("a", ["x"]))
    monkeypatch.setattr(index_cache, "KEEP_S", -1.0)
    index_cache.load(*made("b", ["x"]))
    assert "a.index" not in [os.path.basename(k) for k in index_cache._kept]


def test_the_reranker_reads_the_closest_in_meaning_too():
    """Every document's first hit has the same fused rank, so ranks alone could leave out the one that matters."""
    pool = [{"chunk_id": i, "rrf_score": 0.016, "score": 1.5, "dense_rank": 0} for i in range(30)]
    pool.append({"chunk_id": 99, "rrf_score": 0.009, "score": 0.2, "dense_rank": 7})
    words = {"chunk_id": 98, "rrf_score": 0.02, "score": 8.1, "bm25_rank": 0}       # found by its words alone
    got = [c["chunk_id"] for c in library_search.pick([*pool, words], 6)]
    assert len(got) == 6 and 99 in got and 98 in got


@pytest.mark.parametrize("text, due", [
    ("Hand in the essay by 18 December.", 1), ("The rent is due 04/01/2026.", 1), ("It ends in May.", 1),
    ("You may return it at any time.", 0), ("The market must not close.", 0), ("Submit it by the 3rd of\nMay.", 1),
])
def test_the_quick_look_misses_no_date(text, due):
    assert bool(date_passages.score(text, set())) is bool(due)
