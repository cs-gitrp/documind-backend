"""Untrusted uploads are parsed in a limited child process (services/safe_parse.py)."""

import sys
import time

import fitz
import pytest

from services import safe_parse
from services.ingestion import read_document


@pytest.fixture
def isolated(monkeypatch):
    monkeypatch.setenv("PARSE_ISOLATED", "1")


def _pdf(path, pages):
    doc = fitz.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"Page {i + 1} says hello.")
    doc.save(path)
    return str(path)


def test_a_normal_file_is_read_in_a_child_process(isolated, tmp_path):
    pages, n = read_document(_pdf(tmp_path / "ok.pdf", 3), "pdf")
    assert n == 3 and pages[2] == {"page": 3, "text": "Page 3 says hello.\n"}


def test_too_many_pages_is_refused_before_reading(isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("PARSE_MAX_PAGES", "2")                 # the child reads its limits from the environment
    with pytest.raises(safe_parse.FileRefused, match="has 3 pages; DocuMind reads up to 2"):
        read_document(_pdf(tmp_path / "long.pdf", 3), "pdf")


def test_the_child_starts_few_threads_however_many_cores_the_machine_has(isolated, monkeypatch):
    monkeypatch.setenv("CPU_THREADS", "192")
    got = safe_parse.run("tests.parse_targets.environment", "CPU_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "OPENCV_FOR_THREADS_NUM", "MALLOC_ARENA_MAX")
    assert got == ["4", "4", "4", "4", "2"]


def test_a_scanned_page_is_read_within_the_memory_limit(isolated, tmp_path):
    from services.pages import read_pdf_isolated

    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "The deposit is 4,800 euros.", fontsize=20)
    scan = fitz.open()
    page = scan.new_page()
    page.insert_image(page.rect, pixmap=doc[0].get_pixmap(dpi=150))
    scan.save(tmp_path / "scan.pdf")
    pages, _ = read_pdf_isolated(str(tmp_path / "scan.pdf"))
    assert "4,800 euros" in pages[0]["text"]


def test_a_parser_that_hangs_is_stopped(isolated, monkeypatch):
    monkeypatch.setattr(safe_parse, "TIMEOUT_S", 3)
    t0 = time.monotonic()
    with pytest.raises(safe_parse.FileRefused, match="took longer than 3 s"):
        safe_parse.run("tests.parse_targets.sleepy", 60)
    assert time.monotonic() - t0 < 20


def test_a_parser_that_crashes_is_reported_not_fatal(isolated):
    with pytest.raises(safe_parse.FileRefused, match="exit code 3"):
        safe_parse.run("tests.parse_targets.crashes")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the memory limit is Linux-only (the Space, Docker)")
def test_a_memory_bomb_is_refused(isolated, monkeypatch):
    monkeypatch.setenv("PARSE_MEMORY_MB", "300")
    with pytest.raises(safe_parse.FileRefused, match="needs more memory to read than DocuMind allows"):
        safe_parse.run("tests.parse_targets.allocate", 2000)


def test_too_much_text_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(safe_parse, "MAX_CHARS", 10)
    (tmp_path / "big.txt").write_text("x" * 50, encoding="utf-8")
    with pytest.raises(safe_parse.FileRefused, match="50 characters of text; DocuMind reads up to 10"):
        read_document(str(tmp_path / "big.txt"), "txt")


def test_a_long_read_reports_progress_from_the_child(isolated):
    seen = []
    assert safe_parse.run_streaming("tests.parse_targets.counts", 3, progress=seen.append) == 3
    assert seen == ["step 1 of 3", "step 2 of 3", "step 3 of 3"]


def test_a_long_read_that_runs_over_its_limit_is_stopped(isolated):
    seen = []
    t0 = time.monotonic()
    with pytest.raises(safe_parse.FileRefused, match="took longer than 2 s"):
        safe_parse.run_streaming("tests.parse_targets.counts_slowly", 60, progress=seen.append, timeout_s=2)
    assert time.monotonic() - t0 < 20 and seen[:1] == ["step 1"]       # progress arrived while it ran
