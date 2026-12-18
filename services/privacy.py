"""
Personal-data scan and redaction: what personal information a document holds, and a truly redacted copy.

Found two ways, after indexing, in the background (artifact kind "privacy"):
  rules     exact formats: email addresses, phone numbers, payment card numbers (Luhn-checked), Indian PAN and
            Aadhaar numbers, US social security numbers, IBANs;
  the model DocuMind's own entity model (M4, GLiNER, zero-shot) asked for people's names, street addresses, dates
            of birth and medical conditions: things no pattern can find.
Rules win where both fire (the model calls a phone number an "ID" now and then). Each finding keeps its page.

The redacted copy removes the text itself (PyMuPDF redactions are applied, not drawn over), and on scanned pages
also blacks out the pixels underneath, so the personal data is gone from the file, not just hidden. Word and text
files come back as text with each item replaced by its kind.
"""

from __future__ import annotations

import logging
import re

from services import artifacts, features, jobs

logger = logging.getLogger(__name__)
features.register("privacy", default=True)

VERSION = "1"
MAX_CHUNKS = 400
MODEL_THRESHOLD = 0.6

KINDS = {
    "person": "Names", "address": "Addresses", "birth_date": "Dates of birth", "phone": "Phone numbers",
    "email": "Email addresses", "gov_id": "ID numbers", "card": "Card numbers", "bank": "Bank accounts",
    "medical": "Health information",
}
_MODEL_LABELS = {"person": "person", "street address": "address", "date of birth": "birth_date",
                 "medical condition": "medical"}

_RULES: list[tuple[str, re.Pattern]] = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("card", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("gov_id", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),                                   # Indian PAN
    ("gov_id", re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b")),                       # Aadhaar (12 digits)
    ("gov_id", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),     # US SSN
    ("bank", re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,3})?\b")),  # IBAN
    ("phone", re.compile(r"(?<![\w+])(?:\+\d{1,3}[ -]?)?(?:\(\d{2,4}\)[ -]?)?\d{3,5}[ -]?\d{3,5}(?:[ -]?\d{2,4})?(?![\w])")),
]


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
        alt = not alt
    return total % 10 == 0


def _valid(kind: str, text: str) -> bool:
    digits = re.sub(r"\D", "", text)
    if kind == "card":
        return 13 <= len(digits) <= 19 and _luhn(digits)
    if kind == "phone":
        # a phone number has 10-13 digits and isn't a year range, a date or a plain amount
        return 10 <= len(digits) <= 13 and not re.fullmatch(r"(19|20)\d{2}[ -]?(19|20)\d{2}", text.strip())
    return True


def scan_text(text: str, model=None) -> list[dict]:
    """[{kind, text, start, end, source}] for one passage; rule findings first, model ones where they don't overlap."""
    found: list[dict] = []
    taken: list[tuple[int, int]] = []

    def free(s: int, e: int) -> bool:
        return all(e <= a or s >= b for a, b in taken)

    for kind, pattern in _RULES:
        for m in pattern.finditer(text):
            if _valid(kind, m.group()) and free(m.start(), m.end()):
                found.append({"kind": kind, "text": m.group().strip(), "start": m.start(), "end": m.end(), "source": "rule"})
                taken.append((m.start(), m.end()))
    if model is not None:
        try:
            ents = model.extract(text, list(_MODEL_LABELS), MODEL_THRESHOLD)
        except Exception as e:  # noqa: BLE001 — the rules still stand without the model
            logger.warning("privacy: entity model failed: %s", e)
            ents = []
        for ent in ents:
            kind = _MODEL_LABELS.get(ent.label)
            if kind and len(ent.text.strip()) > 2 and free(ent.start, ent.end):
                found.append({"kind": kind, "text": ent.text.strip(), "start": ent.start, "end": ent.end, "source": "model"})
                taken.append((ent.start, ent.end))
    return found


def mask(kind: str, text: str) -> str:
    """Enough to recognise it, not enough to copy it: 'P**** S*****', '+91 ••••• 12345', 'j***@example.com'."""
    if kind == "email":
        user, _, host = text.partition("@")
        return f"{user[:1]}***@{host}"
    if kind in ("phone", "card", "gov_id", "bank"):
        keep = re.sub(r"\W", "", text)[-4:]
        return f"•••• {keep}"
    return " ".join(w[:1] + "*" * max(len(w) - 1, 1) for w in text.split())


def scan_document(doc_id: str, report=None) -> dict:
    from services import entities
    from services.brief import load_chunks

    chunks = load_chunks(doc_id)[:MAX_CHUNKS]
    model = entities.get_model()
    items: dict[tuple, dict] = {}
    for i, c in enumerate(chunks):
        if report and i % 20 == 0:
            report(f"Scanning for personal data ({i + 1} of {len(chunks)} passages)", 10 + 80 * i / max(len(chunks), 1))
        for f in scan_text(c["chunk"], model):
            key = (f["kind"], " ".join(f["text"].lower().split()))
            it = items.setdefault(key, {"kind": f["kind"], "value": f["text"], "masked": mask(f["kind"], f["text"]),
                                        "pages": [], "source": f["source"]})
            if c["page"] not in it["pages"]:
                it["pages"].append(c["page"])
    out = sorted(items.values(), key=lambda x: (list(KINDS).index(x["kind"]), x["pages"][0] if x["pages"] else 0))
    counts = {k: sum(1 for x in out if x["kind"] == k) for k in KINDS if any(x["kind"] == k for x in out)}
    return {"items": out, "counts": counts, "total": len(out), "names_model": model is not None, "labels": KINDS}


@artifacts.register("privacy", version=VERSION, feature="privacy")
def build_privacy(doc, params, report):
    return jobs.BuildOutput(payload=scan_document(doc.id, report))


# ── The redacted copy ──

def redact_pdf(src: str, items: list[dict]) -> bytes:
    """The PDF with every item's text removed and, on scanned pages, its pixels blacked out."""
    import fitz

    pdf = fitz.open(src)
    for page in pdf:
        hits = 0
        for it in items:
            for rect in page.search_for(it["value"]):
                page.add_redact_annot(rect, fill=(0, 0, 0))
                hits += 1
        if hits:
            page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)
    out = pdf.tobytes(garbage=3, deflate=True)
    pdf.close()
    return out


def redact_text(text: str, items: list[dict]) -> str:
    for it in sorted(items, key=lambda x: -len(x["value"])):
        text = text.replace(it["value"], f"[{KINDS[it['kind']].rstrip('s').upper()} REMOVED]")
    return text
