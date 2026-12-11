"""
U1 check: do scanned documents answer as well as the same documents born digital? (PRD U1 target: >= 90% of
the born-digital score.)

    python -m evals.scanned.run                 # retrieval: same 54 benchmark questions, production retrieval

The benchmark corpus is "printed and scanned" two ways, then indexed through the real ingestion path (page
classification, RapidOCR, text layer):
  clean     200 dpi, as rendered
  degraded  150 dpi grayscale, 0.4-0.8 degree skew, sensor noise, slight blur, JPEG quality 60 (an office scan)
Northwind (a .txt) is first typeset to PDF pages. Scores use the benchmark's own evidence matching (strict: an
OCR typo inside a quote counts as a miss) against the born-digital indexes, with paired bootstrap CIs.
Writes evals/scanned/results.json.
"""

from __future__ import annotations

import io
import json
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCANS = HERE / ".scans"

from evals.benchmark import run as bench  # noqa: E402, I001  (points INDEX_DIR at the benchmark's indexes first)

GATE = 0.90


def _typeset(text: str) -> "fitz.Document":  # noqa: F821
    import fitz

    doc = fitz.open()
    rest = text
    while rest.strip():
        page = doc.new_page(width=612, height=792)
        # insert_textbox returns the unused space (<0 when it overflows): fit a slice per page
        lo, hi = 1, len(rest)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            probe = fitz.open().new_page(width=612, height=792)
            if probe.insert_textbox(fitz.Rect(72, 72, 540, 720), rest[:mid], fontsize=11, fontname="helv") >= 0:
                lo = mid
            else:
                hi = mid - 1
        cut = rest.rfind("\n", 0, lo) if rest.rfind("\n", 0, lo) > lo * 0.6 else lo
        page.insert_textbox(fitz.Rect(72, 72, 540, 720), rest[:cut], fontsize=11, fontname="helv")
        rest = rest[cut:].lstrip("\n")
    return doc


def scan(src_path: Path, variant: str, rng: random.Random) -> Path:
    """An image-only PDF of the document, as a scanner would produce it."""
    import fitz
    import numpy as np
    from PIL import Image, ImageFilter

    out = SCANS / f"{src_path.stem}__{variant}.pdf"
    if out.exists():
        return out
    src = _typeset(src_path.read_text(encoding="utf-8")) if src_path.suffix == ".txt" else fitz.open(src_path)
    dst = fitz.open()
    for page in src:
        if variant == "clean":
            pix = page.get_pixmap(dpi=200)
            img_bytes, w, h = pix.tobytes("png"), page.rect.width, page.rect.height
        else:
            pix = page.get_pixmap(dpi=150, colorspace=fitz.csGRAY)
            img = Image.frombytes("L", (pix.w, pix.h), pix.samples)
            img = img.rotate(rng.choice([-1, 1]) * rng.uniform(0.4, 0.8), resample=Image.BICUBIC, fillcolor=255, expand=False)
            arr = np.asarray(img, dtype=np.float32) + np.asarray(np.random.default_rng(rng.randrange(1 << 30)).normal(0, 9, (pix.h, pix.w)), dtype=np.float32)
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=60)
            img_bytes, w, h = buf.getvalue(), page.rect.width, page.rect.height
        p = dst.new_page(width=w, height=h)
        p.insert_image(p.rect, stream=img_bytes)
    SCANS.mkdir(parents=True, exist_ok=True)
    dst.save(out, garbage=3, deflate=True)
    return out


def main() -> None:
    import shutil

    from evals.benchmark.corpus_utils import paired_bootstrap
    from services.ingestion import run_ingestion
    from services.retrieval import retrieve_hybrid

    bench.build_indexes()
    questions = [json.loads(x) for x in (bench.BENCH / "questions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    answerable = [q for q in questions if q["evidence"]]
    docs = sorted({q["doc"] for q in answerable})
    rng = random.Random(0)
    results = {"questions": len(answerable), "gate": GATE, "variants": {}}

    base = {q["id"]: bench.score(q, retrieve_hybrid(bench.doc_id(q["doc"]), q["question"], bench.TOP_K)) for q in answerable}
    for variant in ("clean", "degraded"):
        info = {}
        for d in docs:
            pdf = scan(bench.CORPUS_DIR / d, variant, rng)
            did = f"{Path(d).stem}__{variant}"
            if not (bench.INDEX_DIR / f"{did}_meta.json").exists():
                work = SCANS / f"{did}.work.pdf"         # ingestion writes the text layer into the file it reads
                shutil.copy(pdf, work)
                t = time.perf_counter()
                r = run_ingestion(str(work), "pdf", did, bench.CHUNK_SIZE, bench.CHUNK_OVERLAP)
                info[d] = {"pages": r["page_count"], "chunks": r["chunk_count"], "ocr_pages": r["report"]["ocr_pages"],
                           "seconds": round(time.perf_counter() - t, 1)}
                print(variant, d, info[d], flush=True)
        rows = {q["id"]: bench.score(q, retrieve_hybrid(f"{Path(q['doc']).stem}__{variant}", q["question"], bench.TOP_K))
                for q in answerable}
        out = {"ingestion": info}
        for m in ("hit@1", "hit@5", "mrr@5", "recall@5"):
            a = [base[q["id"]][m] for q in answerable]
            b = [rows[q["id"]][m] for q in answerable]
            born, scanned = statistics.mean(a), statistics.mean(b)
            out[m] = {"born_digital": round(born, 4), "scanned": round(scanned, 4),
                      "ratio": round(scanned / born, 4) if born else None, "diff_ci": paired_bootstrap(a, b)}
        out["passes_gate"] = all(out[m]["ratio"] is not None and out[m]["ratio"] >= GATE for m in ("hit@5", "mrr@5"))
        out["misses"] = [{"id": q["id"], "question": q["question"], "born_rank": base[q["id"]]["rank"], "scanned_rank": rows[q["id"]]["rank"]}
                         for q in answerable if rows[q["id"]]["rank"] != base[q["id"]]["rank"]]
        results["variants"][variant] = out
        print(variant, {m: out[m] for m in ("hit@1", "hit@5", "mrr@5")}, "gate", out["passes_gate"], flush=True)
    (HERE / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
