"""U1 tables and charts (services/page_vision.py): page choice, DocLang parsing, chunks, index updates, the job.

The DocLang fixtures are real Granite Docling v2-500M outputs (CPU, 5 Dec 2026): IRS Pub. 501 page 10
(a 3-column table whose first column spans rows) and the Fed's Financial Stability Report page 15 (three
line charts).
"""

import json
from pathlib import Path

import fitz
import numpy as np
import pytest

from services import gpu
from services import page_vision as pv


@pytest.fixture
def vision_on(monkeypatch):
    """The page reader launches dark (off by default); these tests switch it on like a deployment would."""
    monkeypatch.setenv("FEATURE_VISION_PAGES", "1")

FIX = Path(__file__).parent / "fixtures" / "vision"


def _doclang(name):
    return (FIX / name).read_text(encoding="utf-8")


# ── Parsing ──

def test_a_table_keeps_its_title_headers_and_every_row():
    tables, _ = pv.parse(_doclang("irs-p501-p10.doclang"), 10)
    assert len(tables) == 1
    t = tables[0]
    assert t.title.startswith("Table 4. Who Is a Qualifying Person")
    assert t.headers == ["IF the person is your . . .", "AND . . .", "THEN that person is . . ."]
    assert len(t.rows) == 9
    # the first column spans rows in the printed table: every row repeats it, so each row stands alone
    assert all(r[0].startswith("qualifying") for r in t.rows)


def test_charts_are_found_with_their_titles_and_places():
    _, figures = pv.parse(_doclang("fed-fsr-p15.doclang"), 15)
    charts = [f for f in figures if f.is_chart]
    assert len(charts) == 3
    assert charts[0].caption.startswith("Figure 1.2.")
    assert charts[2].caption.startswith("Figure 1.4.")
    # Docling took figure 1.3's source line as its caption; the heading before it is the real title
    assert charts[1].caption.startswith("Figure 1.3.") and "Source:" in charts[1].caption
    assert all(0 <= v <= pv.GRID for f in charts for v in f.box)


# ── Chunks ──

def test_table_rows_name_their_columns_and_long_tables_split_with_the_title():
    tables, _ = pv.parse(_doclang("irs-p501-p10.doclang"), 10)
    chunks = pv.table_chunks(tables[0], max_chars=1024)
    assert len(chunks) > 1 and all(len(c) <= 1024 for c in chunks)
    assert chunks[0].startswith("Table on page 10: Table 4.")
    assert chunks[1].startswith("Table on page 10: Table 4.") and "(continued)" in chunks[1]
    row = chunks[0].splitlines()[1]
    assert row.startswith("- IF the person is your . . .: qualifying child")
    assert "AND . . .: the child is single" in row and "THEN that person is . . .: a qualifying person" in row


def test_a_section_row_is_carried_into_the_rows_under_it_and_empty_cells_say_so():
    t = pv.Table(21, "Who pays first", ["Your situation", "Medicare pays first", "Other insurance pays first"], [
        ["You have Medicaid", "✓", ""],
        ["You're 65 or older and have employer coverage"],
        ["If your employer has 20 or more employees", "", "✓"],
    ])
    text = pv.table_chunks(t)[0]
    assert "- Your situation: You have Medicaid · Medicare pays first: ✓ · Other insurance pays first: (empty)" in text
    assert ("- Your situation: You're 65 or older and have employer coverage → If your employer has 20 or more "
            "employees · Medicare pays first: (empty) · Other insurance pays first: ✓") in text


def test_a_chart_chunk_says_it_was_read_by_a_model_and_long_summaries_split_with_the_title():
    f = pv.Figure(15, "line_chart", "Figure 1.4. The price-to-earnings ratio climbed")
    [text] = pv.figure_chunks(f, {"chart2summary": "The ratio rose  to about 22.", "chart2csv": "Year,Ratio\n2024,22"})
    lines = text.splitlines()
    assert lines == ["Figure on page 15: Figure 1.4. The price-to-earnings ratio climbed", f"({pv.FIGURE_NOTE})",
                     "The ratio rose to about 22."]                    # chart2csv is never used (invented values)
    long = "\n\n".join(f"Paragraph {i} " + "word " * 120 for i in range(4))
    parts = pv.figure_chunks(f, {"chart2summary": long})
    assert len(parts) > 1 and all(len(p) <= 1024 for p in parts)
    assert all(p.startswith("Figure on page 15: Figure 1.4.") and f"({pv.FIGURE_NOTE})" in p for p in parts)
    assert pv.figure_chunks(f, {}) == []               # no description: no chunk (the page text already has the labels)


# ── Index ──

def _index(doc_id, texts, tmp_path):
    import faiss

    from services.embeddings import get_model

    vecs = get_model().encode(texts).astype(np.float32)
    idx = faiss.IndexFlatL2(vecs.shape[1])
    idx.add(vecs)
    faiss.write_index(idx, str(tmp_path / f"{doc_id}.index"))
    meta = {"chunks": texts, "pages": [1] * len(texts), "spans": [[0, 5]] * len(texts)}
    (tmp_path / f"{doc_id}_meta.json").write_text(json.dumps(meta))


def test_vision_chunks_are_appended_and_a_rerun_replaces_them(tmp_path):
    _index("d1", ["alpha text", "beta text"], tmp_path)
    total = pv.add_chunks("d1", [{"text": "Table on page 3: x", "page": 3, "kind": "table"}], index_dir=tmp_path)
    assert total == 3
    total = pv.add_chunks("d1", [{"text": "Table on page 3: y", "page": 3, "kind": "table"},
                                  {"text": "Figure on page 4: z", "page": 4, "kind": "figure"}], index_dir=tmp_path)
    meta = json.loads((tmp_path / "d1_meta.json").read_text())
    assert total == 4
    assert meta["chunks"][:2] == ["alpha text", "beta text"]          # text chunk ids never move
    assert meta["chunks"][2:] == ["Table on page 3: y", "Figure on page 4: z"]
    assert meta["kinds"] == ["text", "text", "table", "figure"]
    assert meta["pages"] == [1, 1, 3, 4] and meta["spans"] == [[0, 5], [0, 5], None, None]
    import faiss

    assert faiss.read_index(str(tmp_path / "d1.index")).ntotal == 4


def test_retrieval_reports_the_kind_of_a_table_chunk(tmp_path, monkeypatch):
    from services import retrieval

    _index("d2", ["The weather was mild all week.", "Lunch is served at noon."], tmp_path)
    pv.add_chunks("d2", [{"text": "Table on page 2: Fees\n- Item: Late fee · Amount: $35", "page": 2, "kind": "table"}],
                  index_dir=tmp_path)
    monkeypatch.setattr(retrieval, "INDEX_DIR", str(tmp_path))
    index, meta = retrieval._load_index_and_meta("d2")
    hits = retrieval._bm25_retrieve(meta, "late fee amount", 3) + retrieval._dense_retrieve(index, meta, "late fee amount", 3)
    table = [h for h in hits if h["chunk"].startswith("Table on page 2")]
    assert table and all(h["kind"] == "table" for h in table)
    assert all("kind" not in h for h in hits if not h["chunk"].startswith("Table"))


# ── Choosing pages ──

def _pdf(tmp_path, pages):
    doc = fitz.open()
    for kind in pages:
        p = doc.new_page(width=612, height=792)
        if kind == "table":
            for r in range(6):                       # a ruled 6 x 3 grid with words in the cells
                for c in range(3):
                    rect = fitz.Rect(72 + c * 150, 100 + r * 30, 72 + (c + 1) * 150, 130 + r * 30)
                    p.draw_rect(rect, color=(0, 0, 0), width=0.8)
                    p.insert_text((rect.x0 + 4, rect.y0 + 18), f"r{r}c{c}", fontsize=10)
        else:
            p.insert_textbox(fitz.Rect(72, 72, 540, 720), "Plain running text. " * 120, fontsize=11)
    path = tmp_path / "t.pdf"
    doc.save(path)
    return str(path)


def test_table_pages_are_picked_and_plain_pages_are_not(tmp_path):
    path = _pdf(tmp_path, ["text", "table", "text", "table"])
    assert pv.select_pages(path, ["text"] * 4) == [2, 4]
    assert pv.select_pages(path, ["text"] * 4, limit=1) == [2]   # equal scores: the earlier page first
    assert pv.select_pages(path, ["empty"] * 4) == []


def test_scanned_pages_are_picked_by_their_ruling_lines(tmp_path):
    path = _pdf(tmp_path, ["text", "table"])
    assert pv.select_pages(path, ["scanned", "scanned"]) == [2]


# ── The job ──

def test_without_a_gpu_the_job_stops_before_reading_anything(vision_on, tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "select_pages", lambda *a, **k: pytest.fail("pages chosen without a GPU"))
    assert pv.enrich("x", "missing.pdf", []) == {"status": "no_gpu"}


def test_with_a_gpu_the_job_reads_the_picked_pages_and_indexes_tables_and_charts(vision_on, tmp_path, monkeypatch):
    path = _pdf(tmp_path, ["text"] * 15)
    monkeypatch.setattr(pv.gpu, "available", lambda: True)
    monkeypatch.setattr(pv, "select_pages", lambda p, k: [10, 15])
    seen = {}

    def convert(images, fallback=None):
        seen["pages"] = len(images)
        return [_doclang("irs-p501-p10.doclang"), _doclang("fed-fsr-p15.doclang")]

    def describe(images, fallback=None):
        seen["charts"] = len(images)
        return [{"chart2summary": f"Summary {i}.", "chart2csv": ""} for i in range(len(images))]

    monkeypatch.setattr(pv, "convert_pages", convert)
    monkeypatch.setattr(pv, "describe_charts", describe)
    added = {}
    monkeypatch.setattr(pv, "add_chunks", lambda doc_id, items: added.setdefault("items", items) and 99)
    r = pv.enrich("doc", path, ["text"] * 15)
    assert seen == {"pages": 2, "charts": 3}
    assert r["status"] == "done" and r["pages"] == [10, 15] and r["tables"] == 1 and r["charts"] == 3
    kinds = [i["kind"] for i in added["items"]]
    assert kinds.count("figure") == 3 and kinds.count("table") == r["chunks"] - 3
    assert {i["page"] for i in added["items"] if i["kind"] == "figure"} == {15}


def test_tables_still_go_in_when_the_chart_model_has_no_gpu_left(vision_on, tmp_path, monkeypatch):
    path = _pdf(tmp_path, ["text"] * 15)
    monkeypatch.setattr(pv.gpu, "available", lambda: True)
    monkeypatch.setattr(pv, "select_pages", lambda p, k: [10, 15])
    monkeypatch.setattr(pv, "convert_pages", lambda images, fallback=None: [_doclang("irs-p501-p10.doclang"), _doclang("fed-fsr-p15.doclang")])

    def no_gpu(images, fallback=None):
        raise gpu.GpuUnavailable("budget spent")

    monkeypatch.setattr(pv, "describe_charts", no_gpu)
    monkeypatch.setattr(pv, "add_chunks", lambda doc_id, items: len(items))
    r = pv.enrich("doc", path, ["text"] * 15)
    assert r["status"] == "done" and r["tables"] == 1 and r["charts"] == 0 and r["charts_pending"] is True


def test_background_gpu_tasks_ask_for_the_background_share_of_the_budget(monkeypatch):
    class FakeSpaces:
        @staticmethod
        def GPU(duration):  # noqa: N802 — mirrors spaces.GPU
            return lambda fn: fn

    monkeypatch.setattr(gpu, "_spaces", FakeSpaces)
    monkeypatch.setenv("SPACES_ZERO_GPU", "1")
    monkeypatch.setattr(gpu.features, "enabled", lambda name: True)
    asked = []
    monkeypatch.setattr(gpu.quota, "allow", lambda res, amount, background=False: asked.append((res, amount, background)) or True)
    monkeypatch.setattr(gpu.quota, "add", lambda *a: None)

    @gpu.gpu_task(duration=60, background=True)
    def later(x):
        return x * 2

    @gpu.gpu_task(duration=5)
    def now(x):
        return x

    assert later(2) == 4 and now(1) == 1
    assert asked == [("gpu_seconds", 60, True), ("gpu_seconds", 5, False)]


# ── Short values go to the column their words sit under ──

def _grid_page(tmp_path, rows):
    """A born-digital table: header 'Situation | Plan A pays | Plan B pays' at x 72 / 300 / 450, one row per
    entry: (label, column of the mark or None)."""
    doc = fitz.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((72, 100), "Situation", fontsize=10)
    p.insert_text((290, 100), "Plan A pays", fontsize=10)
    p.insert_text((440, 100), "Plan B pays", fontsize=10)
    for i, (label, col, mark) in enumerate(rows):
        y = 130 + i * 24
        p.insert_text((72, y), label, fontsize=10)
        if col:
            p.insert_text((310 if col == 1 else 460, y), mark, fontsize=10)
    path = tmp_path / "grid.pdf"
    doc.save(path)
    return fitz.open(path)[0]


def _model_table(rows, headers=("Situation", "Plan A pays", "Plan B pays")):
    # the page model's box: the whole upper page on the 512 grid
    return pv.Table(1, "Who pays", list(headers), [list(r) for r in rows], (40, 50, 480, 300))


def test_a_value_the_model_shifted_left_goes_back_to_its_column(tmp_path):
    page = _grid_page(tmp_path, [("You have plan one", 1, "Yes"), ("You have plan two", 2, "Yes"), ("You have plan three", 2, "Yes")])
    # Granite Docling's failure: every mark in the first value column
    t, stats = pv.place_cells(_model_table([("You have plan one", "Yes", ""), ("You have plan two", "Yes", ""),
                                            ("You have plan three", "Yes", "")]), page)
    assert [r[1:] for r in t.rows] == [["Yes", ""], ["", "Yes"], ["", "Yes"]]
    assert stats == {"checked": 3, "moved": 4, "unverified": 0}


def test_numbers_with_an_empty_cell_keep_their_columns(tmp_path):
    page = _grid_page(tmp_path, [("Commercial real estate", 1, "-2.0"), ("Farmland", 2, "3.0")])
    # Fed Table 1.1's failure: values shifted into the empty cell before them
    t, _ = pv.place_cells(_model_table([("Commercial real estate", "-2.0", ""), ("Farmland", "3.0", "")]), page)
    assert [r[1:] for r in t.rows] == [["-2.0", ""], ["", "3.0"]]


def test_a_section_row_and_repeated_merged_labels_are_found(tmp_path):
    page = _grid_page(tmp_path, [("Single", 1, "$15,750"), ("65 or older", 2, "$17,750")])
    # the printed table shows "Single" once; the model repeats it on the row it spans
    t, stats = pv.place_cells(_model_table([("Under these rules",), ("Single", "$15,750", ""),
                                            ("Single", "$17,750", "")]), page)
    assert t.rows[0] == ["Under these rules"]
    assert [r[1:] for r in t.rows[1:]] == [["$15,750", ""], ["", "$17,750"]]
    assert stats["unverified"] == 0


def test_a_table_with_empty_cells_it_cannot_check_is_dropped(tmp_path):
    page = _grid_page(tmp_path, [("You have plan one", 1, "Yes")])
    # the mark isn't on the page as text (a scan whose OCR skipped the tick): don't guess
    t, stats = pv.place_cells(_model_table([("You have plan one", "✓", "")]), page)
    assert t is None and stats["unverified"] == 1


def test_a_full_table_it_cannot_check_is_kept_as_read(tmp_path):
    page = _grid_page(tmp_path, [])
    t, _ = pv.place_cells(_model_table([("Row one", "1", "2")]), page)
    assert t is not None and t.rows == [["Row one", "1", "2"]]


def test_the_chunks_step_drops_unchecked_tables_and_counts_moves(tmp_path, monkeypatch):
    _grid_page(tmp_path, [("You have plan one", 2, "Yes")])
    path = str(tmp_path / "grid.pdf")
    monkeypatch.setattr(pv, "parse", lambda dl, p: ([_model_table([("You have plan one", "Yes", "")]),
                                                     _model_table([("Ghost row", "✓", "")])], []))
    items, stats = pv.chunks_from(path, {1: "<doclang/>"}, {})
    assert stats["tables"] == 1 and stats["tables_dropped"] == 1 and stats["cells_moved"] == 2
    assert "Plan A pays: (empty) · Plan B pays: Yes" in items[0]["text"]


def test_the_page_reader_is_off_unless_a_deployment_switches_it_on(monkeypatch, tmp_path):
    monkeypatch.delenv("FEATURE_VISION_PAGES", raising=False)
    from services import features

    assert features.enabled("vision_pages") is False
    assert pv.enrich("job", str(tmp_path / "x.pdf"), []) == {"status": "off"}
