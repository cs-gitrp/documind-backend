"""Images as documents: a picture becomes a searchable one-page PDF (real OCR), its AI description is a marked passage,
a wordless photo is searchable through that description, and answers about a picture show it to a vision model."""

import io
import json
import uuid

import fitz
from fastapi.testclient import TestClient
from PIL import Image

from main import app
from models.database import init_db
from services import image_docs

init_db()
client = TestClient(app)

TEXT = "Remote employees must use the company VPN.\nThe home office allowance is 500 dollars."


def _photo_of_text(fmt: str = "PNG") -> bytes:
    src = fitz.open()
    page = src.new_page(width=420, height=200)
    page.insert_textbox(fitz.Rect(30, 30, 390, 170), TEXT, fontsize=13, fontname="helv")
    img = Image.open(io.BytesIO(src[0].get_pixmap(dpi=200).tobytes("png"))).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _blank_photo() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (900, 600), (180, 40, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def _upload(data: bytes, name: str):
    h = {"X-Client-Id": f"img-{uuid.uuid4()}"}
    r = client.post("/api/documents/upload", files={"file": (name, io.BytesIO(data), "image/png")}, headers=h)
    return r, h


def _doc(h, doc_id):
    return next(d for d in client.get("/api/documents/", headers=h).json() if d["id"] == doc_id)


def test_a_photo_of_text_is_read_by_ocr_and_described(monkeypatch):
    monkeypatch.setattr(image_docs, "describe", lambda path: "A printed notice about remote work rules on white paper.")
    r, h = _upload(_photo_of_text(), "notice.png")
    assert r.status_code == 200, r.text
    doc = _doc(h, r.json()["id"])
    assert doc["status"] == "indexed" and doc["file_type"] == "pdf" and doc["origin"] == "image" and doc["ocr_pages"] == 1
    page_text = client.get(f"/api/documents/{doc['id']}/pages/1/text", headers=h).json()["text"]
    assert "VPN" in page_text                                            # words written over the picture: highlightable
    from services.brief import load_chunks

    chunks = load_chunks(doc["id"])
    assert any("500 dollars" in c["chunk"] for c in chunks)
    assert chunks[-1]["chunk"].startswith("Image description (Described by an AI model")


def test_a_wordless_photo_is_searchable_through_its_description(monkeypatch):
    monkeypatch.setattr(image_docs, "describe", lambda path: "A photo of a red bicycle leaning against a brick wall in the sun.")
    r, h = _upload(_blank_photo(), "bike.jpg")
    doc = _doc(h, r.json()["id"])
    assert doc["status"] == "indexed" and doc["chunk_count"] == 1
    from services.retrieval import retrieve_hybrid

    assert "red bicycle" in retrieve_hybrid(doc["id"], "what colour is the bicycle?", top_k=1)[0]["chunk"]


def test_without_a_vision_model_a_wordless_photo_says_why_it_failed(monkeypatch):
    monkeypatch.setattr(image_docs, "describe", lambda path: None)
    r, h = _upload(_blank_photo(), "empty.jpg")
    doc = _doc(h, r.json()["id"])
    assert doc["status"] == "failed" and "No readable text" in json.dumps(doc)


def test_webp_is_accepted_and_huge_images_are_refused(monkeypatch):
    monkeypatch.setattr(image_docs, "describe", lambda path: None)
    r, _ = _upload(_photo_of_text("WEBP"), "screen.webp")
    assert r.status_code == 200
    monkeypatch.setattr(image_docs, "MAX_PIXELS", 1000)
    r, _ = _upload(_photo_of_text(), "huge.png")
    assert r.status_code == 400 and "too large" in r.text


def test_answers_about_a_picture_show_it_to_a_vision_model_and_fall_back_without_one(tmp_path, monkeypatch):
    from services import llm_router

    pdf = tmp_path / "p.pdf"
    image_docs.to_pdf(_write(tmp_path, _photo_of_text()), str(pdf))
    seen = []

    def stream_text(role, messages, **kw):
        seen.append((role, messages[-1]["content"]))
        if role == "vision" and fail["on"]:
            raise llm_router.AllProvidersFailed("no vision model")
        yield "ok"

    fail = {"on": False}
    monkeypatch.setattr(llm_router, "stream_text", stream_text)
    msgs = [{"role": "system", "content": "rules"}, {"role": "user", "content": "What colour is it?"}]
    assert "".join(image_docs.stream_with_picture(msgs, str(pdf))) == "ok"
    role, content = seen[-1]
    assert role == "vision" and content[1]["type"] == "image_url" and content[1]["image_url"]["url"].startswith("data:image/jpeg")
    assert "read from the picture" in content[0]["text"]
    fail["on"] = True
    assert "".join(image_docs.stream_with_picture(msgs, str(pdf))) == "ok" and seen[-1][0] == "answer"


def _write(tmp_path, data: bytes) -> str:
    p = tmp_path / "in.png"
    p.write_bytes(data)
    return str(p)
