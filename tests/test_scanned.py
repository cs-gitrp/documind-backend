"""U1 scanned PDFs: page classification, reading order, and the real OCR path end to end (RapidOCR on CPU)."""

import io
import uuid

import fitz
import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import pages
from services.pages import Line

init_db()
client = TestClient(app)

TEXT = ("Remote employees must use the company VPN for all work systems.\n"
        "Expense claims for internet costs must be filed within 60 days.\n\n"
        "The company provides a one-time home office allowance of 500 dollars.")


def _text_page(doc: fitz.Document, text: str = TEXT) -> fitz.Page:
    page = doc.new_page(width=420, height=300)
    page.insert_textbox(fitz.Rect(30, 30, 390, 270), text, fontsize=13, fontname="helv")
    return page


def _scanned_pdf(rotate_display: int = 0, text: str = TEXT) -> bytes:
    """A born-digital page rendered to an image-only page (what a scanner produces)."""
    src = fitz.open()
    _text_page(src, text)
    pix = src[0].get_pixmap(dpi=200)
    out = fitz.open()
    page = out.new_page(width=420, height=300)
    page.insert_image(page.rect, pixmap=pix)
    page.set_rotation(rotate_display)
    return out.tobytes()


# ── Classification ──

def test_pages_are_classified():
    doc = fitz.open()
    _text_page(doc)
    doc.new_page()                                                   # blank
    scanned = fitz.open(stream=_scanned_pdf(), filetype="pdf")
    doc.insert_pdf(scanned)
    kinds = [pages.classify(p).kind for p in doc]
    assert kinds == ["text", "empty", "scanned"]


def test_garbled_text_layers_are_recognised():
    assert pages.is_garbled("��� " * 20)
    assert pages.is_garbled("%$#@ ^&*~ |\\<> {}" * 10)
    assert not pages.is_garbled("Expense claims for internet costs must be filed within 60 days. " * 3)


# ── Reading order ──

def L(text, x0, y0, x1, y1):  # noqa: N802
    return Line(text, x0, y0, x1, y1, 0.99)


def test_two_columns_are_read_column_by_column_under_a_full_width_title():
    lines = [L("A Title Across The Page", 50, 20, 550, 40)]
    for i in range(4):
        y = 60 + i * 20
        lines += [L(f"left {i}", 50, y, 280, y + 14), L(f"right {i}", 320, y, 550, y + 14)]
    rows = pages.reading_order(lines, 600)
    order = [r[0].text for r in rows]
    assert order == ["A Title Across The Page", "left 0", "left 1", "left 2", "left 3",
                     "right 0", "right 1", "right 2", "right 3"]


def test_table_cells_edge_to_edge_are_read_cell_by_cell():
    # The AI RMF subcategory tables: the left cell ends at x=206, the right column starts at x=204 (no gap).
    lines = [L("Table 1: Categories and subcategories for the GOVERN function.", 118, 70, 493, 84),
             L("GOVERN 4.2: Organizational teams document the risks and po-", 205, 110, 518, 124),
             L("that considers and", 95, 111, 184, 125),
             L("tential impacts of the AI technology they design, develop, deploy,", 205, 125, 517, 139),
             L("communicates AI", 95, 126, 182, 140),
             L("risk.", 92, 138, 119, 152),
             L("evaluate, and use, and they communicate about the impacts more", 205, 139, 517, 153),
             L("broadly.", 204, 153, 247, 167),
             L("GOVERN 6: Policies", 95, 345, 206, 359),
             L("GOVERN 6.1: Policies and procedures are in place that address", 204, 344, 518, 358)]
    text = pages.paragraphs(pages.reading_order(lines, 612))
    assert "GOVERN 4.2: Organizational teams document the risks and po-\ntential impacts of the AI technology" in text
    assert "that considers and\ncommunicates AI\nrisk." in text


def test_indented_single_column_text_is_not_split_into_columns():
    lines = []
    y = 50
    for i in range(4):          # paragraphs at the margin with short last lines, then an indented list
        lines += [L("The organization should review its incident response plan and", 72, y, 540, y + 12),
                  L("update it after every exercise.", 72, y + 14, 260, y + 26)]
        y += 40
    for i in range(5):
        lines.append(L(f"an indented list item number {i} about recovery", 160, y, 480, y + 12))
        y += 16
    rows = pages.reading_order(lines, 612)
    assert [r[0].y0 for r in rows] == sorted(r[0].y0 for r in rows)          # plain top-to-bottom order


def test_a_form_is_read_row_by_row():
    labels = ["Name:", "Date of birth:", "Address:", "Policy number:", "Phone:"]
    values = ["Mira Okafor", "3 March 1990", "41 Quarry Street", "BL-20417", "555 0100"]
    lines = []
    for i, (k, v) in enumerate(zip(labels, values)):
        lines += [L(k, 72, 100 + 20 * i, 170, 112 + 20 * i), L(v, 200, 100 + 20 * i, 330, 112 + 20 * i)]
    text = pages.paragraphs(pages.reading_order(lines, 612))
    assert text.startswith("Name: Mira Okafor\nDate of birth: 3 March 1990")


def test_single_column_lines_split_by_ocr_are_rejoined_and_paragraphs_kept():
    lines = [L("The tenant", 50, 20, 120, 34), L("must pay rent.", 125, 21, 220, 35),
             L("It is due monthly.", 50, 40, 200, 54),
             L("Repairs are the landlord's job.", 50, 90, 300, 104)]           # a paragraph gap
    text = pages.paragraphs(pages.reading_order(lines, 600))
    assert text == "The tenant must pay rent.\nIt is due monthly.\n\nRepairs are the landlord's job."


# ── Real OCR, end to end ──

def _upload(data: bytes, name: str = "scan.pdf") -> dict:
    h = {"X-Client-Id": f"scan-{uuid.uuid4()}"}
    r = client.post("/api/documents/upload", files={"file": (name, io.BytesIO(data), "application/pdf")}, headers=h)
    assert r.status_code == 200, r.text
    doc_id = r.json()["id"]                     # background ingestion has run by the time the response returns
    doc = next(d for d in client.get("/api/documents/", headers=h).json() if d["id"] == doc_id)
    return {"doc": doc, "h": h, "id": doc_id}


def _words(s: str) -> list[str]:
    return [w.strip(".,").lower() for w in s.split()]


def test_a_scanned_pdf_is_read_indexed_and_made_searchable():
    up = _upload(_scanned_pdf())
    doc = up["doc"]
    assert doc["status"] == "indexed" and doc["ocr_pages"] == 1 and doc["chunk_count"] >= 1 and not doc.get("progress")
    page_text = client.get(f"/api/documents/{up['id']}/pages/1/text", headers=up["h"]).json()["text"]
    assert _words(page_text) == _words(TEXT)                     # the stored file now has the text layer
    chunk = client.get(f"/api/documents/{up['id']}/chunks/0", headers=up["h"]).json()
    assert chunk["span"] is not None and "VPN" in chunk["text"]
    from services.retrieval import retrieve_hybrid

    hits = retrieve_hybrid(up["id"], "home office allowance", top_k=1)
    assert "500 dollars" in hits[0]["chunk"]


def test_an_upside_down_scan_is_turned_upright():
    up = _upload(_scanned_pdf(rotate_display=180))
    assert up["doc"]["status"] == "indexed"
    page_text = client.get(f"/api/documents/{up['id']}/pages/1/text", headers=up["h"]).json()["text"]
    assert _words(page_text) == _words(TEXT)
    from config import UPLOAD_DIR

    with fitz.open(f"{UPLOAD_DIR}/{up['id']}.pdf") as d:
        assert d[0].rotation == 0                                  # shown upright in the viewer too


def test_a_pdf_with_no_text_fails_with_a_reason():
    blank = fitz.open()
    blank.new_page()
    up = _upload(blank.tobytes(), "blank.pdf")
    assert up["doc"]["status"] == "failed"
    assert up["doc"]["error"] == "No readable text was found in this document."


@pytest.fixture(scope="module", autouse=True)
def _cleanup():
    yield
    db = SessionLocal()
    try:
        db.query(Document).filter(Document.client_id.like("scan-%")).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()


def test_a_page_too_large_to_render_is_capped_or_refused():
    doc = fitz.open()
    doc.new_page(width=595, height=842)                          # A4
    doc.new_page(width=2384, height=3370)                        # A0 poster: 160 M pixels at 200 dpi
    doc.new_page(width=14400, height=14400)                      # 200 inches square: over the cap even at 72 dpi
    a4, poster, absurd = doc[0], doc[1], doc[2]
    assert pages.render_dpi(a4, 200) == 200
    dpi = pages.render_dpi(poster, 200)
    pixels = (poster.rect.width / 72 * dpi) * (poster.rect.height / 72 * dpi)
    assert 72 <= dpi < 200 and pixels <= pages.MAX_RENDER_PIXELS
    with pytest.raises(pages.PageTooLarge):
        pages.render_dpi(absurd, 200)


def test_a_scanned_pdf_is_ocred_in_the_limited_child_process(tmp_path, monkeypatch):
    monkeypatch.setenv("PARSE_ISOLATED", "1")
    path = tmp_path / "scan.pdf"
    path.write_bytes(_scanned_pdf())
    seen = []
    page_texts, report = pages.read_pdf_isolated(str(path), progress=seen.append)
    assert report["ocr_pages"] == 1 and seen == ["Reading scanned page 1 of 1"]
    assert _words(TEXT)[:4] == _words(page_texts[0]["text"])[:4]
    assert _words(TEXT)[:4] == _words(fitz.open(path)[0].get_text())[:4]          # the text layer was written


def test_vision_renders_are_capped_too():
    from services import page_vision

    doc = fitz.open()
    doc.new_page(width=14400, height=14400)
    assert page_vision._ruling_lines(doc[0]) == 0                # too large: never picked for the page models
    clip = fitz.Rect(0, 0, 7200, 7200)                           # a 100-inch chart crop at 288 dpi: 829 M pixels
    dpi = pages.render_dpi(doc[0], page_vision.CHART_DPI, clip=clip, min_dpi=1)
    assert (100 * dpi) ** 2 <= pages.MAX_RENDER_PIXELS
