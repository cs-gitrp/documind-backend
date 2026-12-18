"""Personal-data scan and redaction: rules find formatted data (and skip lookalikes), the scan runs after upload, the
library shows what was found, and the redacted copy no longer contains it (text removed, not covered)."""

import io
import uuid

import fitz
from fastapi.testclient import TestClient

from main import app
from models.database import init_db
from services import privacy

init_db()
client = TestClient(app)

TEXT = ("Contact: priya.sharma@example.com, phone +91 98450 12345. PAN ABCDE1234F. Card 4111 1111 1111 1111.\n"
        "Revenue grew from 2019-2023 by 12,345,678 dollars. Invoice 4111 1111 1111 1112 is not a card.")


def test_rules_find_formatted_personal_data_and_skip_lookalikes():
    kinds = {(f["kind"], f["text"]) for f in privacy.scan_text(TEXT)}
    assert ("email", "priya.sharma@example.com") in kinds and ("phone", "+91 98450 12345") in kinds
    assert ("gov_id", "ABCDE1234F") in kinds and ("card", "4111 1111 1111 1111") in kinds
    texts = {t for _, t in kinds}
    assert "2019-2023" not in texts and "12,345,678" not in texts and "4111 1111 1111 1112" not in texts   # no Luhn: not a card
    assert privacy.mask("email", "priya.sharma@example.com") == "p***@example.com"
    assert privacy.mask("card", "4111 1111 1111 1111").endswith("1111") and "4111 1111" not in privacy.mask("card", "4111 1111 1111 1111")


def _pdf() -> bytes:
    pdf = fitz.open()
    page = pdf.new_page(width=500, height=300)
    page.insert_textbox(fitz.Rect(30, 30, 470, 270), TEXT, fontsize=11, fontname="helv")
    return pdf.tobytes()


def test_upload_is_scanned_listed_and_redacted_for_real(monkeypatch):
    monkeypatch.setenv("ENTITY_MODEL", "0")                  # rules only here; the model is tested in evals
    h = {"X-Client-Id": f"privacy-{uuid.uuid4()}"}
    r = client.post("/api/documents/upload", files={"file": ("contacts.pdf", io.BytesIO(_pdf()), "application/pdf")}, headers=h)
    assert r.status_code == 200, r.text
    doc = next(d for d in client.get("/api/documents/", headers=h).json() if d["id"] == r.json()["id"])
    assert doc["privacy"]["total"] >= 4 and doc["privacy"]["counts"]["email"] == 1
    red = client.get(f"/api/documents/{doc['id']}/redacted", headers=h)
    assert red.status_code == 200 and red.headers["content-type"] == "application/pdf"
    text = fitz.open(stream=red.content, filetype="pdf")[0].get_text()
    assert "priya.sharma@example.com" not in text and "ABCDE1234F" not in text and "Revenue grew" in text
    only_email = fitz.open(stream=client.get(f"/api/documents/{doc['id']}/redacted?kinds=email", headers=h).content, filetype="pdf")[0].get_text()
    assert "priya.sharma@example.com" not in only_email and "ABCDE1234F" in only_email
    assert client.get(f"/api/documents/{doc['id']}/redacted", headers={"X-Client-Id": "someone-else"}).status_code == 404
