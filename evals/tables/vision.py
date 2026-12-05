"""
U1 tables and charts, step 1: run the page and chart models on the eval pages and save what they say.

Needs torch + transformers >= 5.23, so it runs outside the server's environment (which stays torch-free): on
a GPU (Kaggle, `evals/tables/kaggle/`) or locally on the CPU (the page model only: the 4B chart model
doesn't fit beside a desktop's other work in 16 GB).

    python -m evals.tables.vision [--pages] [--charts] [--corpus DIR] [--out DIR] [--questions FILE]

  --pages   Granite Docling v2-500M (DocLang) on each eval page, rendered at 144 dpi -> <out>/<file>.p<n>.doclang
  --charts  every picture Docling labels as a chart, cropped at 288 dpi -> Granite Vision 5.0-4B
            <chart2summary> and <chart2csv> -> <out>/<file>.p<n>.fig<k>.json

The model calls mirror services/page_vision.py (`_convert`, `_describe`, `crops`); this file doesn't import
the server so it runs anywhere. Each output records its time and device. `evals.tables.run` scores them.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE_MODEL = "ibm-granite/granite-docling-v2-500m"
CHART_MODEL = "ibm-granite/granite-vision-5.0-4b"
CHART_LABELS = ("chart", "graph", "plot")  # line_chart, bar_chart, pie_chart, scatter_plot, ...

LOC = r'<location value="(\d+)"/>'
PICTURE = re.compile(r'<picture>(?:<label value="([^"]*)"/>)?' + LOC * 4)


def eval_pages(questions: Path) -> list[tuple[str, int]]:
    rows = [json.loads(line) for line in questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted({(r["file"], r["page"]) for r in rows})


def device_info(big: bool):
    """(device, dtype, name). bf16 where the GPU has it; T4 / P100 don't: fp32 for the small page model
    (its card warns fp16/bf16 emulation can emit '!!!!'), fp16 for the 4B chart model (fp32 won't fit)."""
    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        if torch.cuda.is_bf16_supported():
            return "cuda", torch.bfloat16, name
        return "cuda", (torch.float16 if big else torch.float32), name
    torch.set_num_threads(max(1, (__import__("os").cpu_count() or 4)))
    return "cpu", (torch.bfloat16 if big else torch.float32), "cpu"


def run_pages(corpus: Path, out_dir: Path, questions: Path) -> None:
    import pymupdf
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device, dtype, name = device_info(big=False)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(PAGE_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(PAGE_MODEL, dtype=dtype).to(device).eval()
    print(f"page model on {name} ({dtype}) loaded in {time.time() - t0:.0f}s", flush=True)
    for file, page_no in eval_pages(questions):
        out = out_dir / f"{file}.p{page_no}.doclang"
        if out.exists():
            continue
        pix = pymupdf.open(corpus / file)[page_no - 1].get_pixmap(dpi=144)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "<doclang>"}]}]

        def prepare(fine: bool):
            return processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                processor_kwargs={"fine_route": fine},
            ).to(device, dtype=dtype)

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        inputs = prepare(False)
        fine = bool(model.model.predict_fine_route(inputs["pixel_values"], inputs["pixel_attention_mask"])[0])
        if fine:
            inputs = prepare(True)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
        new = ids[0, inputs["input_ids"].shape[1]:]
        doclang = processor.decode(new, skip_special_tokens=False).removesuffix(processor.tokenizer.eos_token)
        secs = time.time() - t0
        out.write_text(doclang, encoding="utf-8")
        (out_dir / f"{file}.p{page_no}.doclang.json").write_text(json.dumps(
            {"seconds": round(secs, 2), "new_tokens": int(len(new)), "fine_route": fine, "device": name,
             "dtype": str(dtype)}), encoding="utf-8")
        print(f"{file} p{page_no}: {len(new)} tokens, {secs:.1f}s", flush=True)


def pictures(doclang: str) -> list[tuple[str, tuple[int, int, int, int]]]:
    return [(m.group(1) or "", tuple(int(v) for v in m.groups()[1:])) for m in PICTURE.finditer(doclang)]


def run_charts(corpus: Path, out_dir: Path, questions: Path) -> None:
    import pymupdf
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device, dtype, name = device_info(big=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(CHART_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(CHART_MODEL, dtype=dtype).to(device).eval()
    print(f"chart model on {name} ({dtype}) loaded in {time.time() - t0:.0f}s", flush=True)
    for file, page_no in eval_pages(questions):
        src = out_dir / f"{file}.p{page_no}.doclang"
        if not src.exists():
            continue
        page = pymupdf.open(corpus / file)[page_no - 1]
        W, H = page.rect.width, page.rect.height
        for k, (label, (x0, y0, x1, y1)) in enumerate(pictures(src.read_text(encoding="utf-8")), 1):
            out = out_dir / f"{file}.p{page_no}.fig{k}.json"
            if out.exists() or not any(w in label for w in CHART_LABELS):
                continue
            clip = pymupdf.Rect(x0 / 512 * W, y0 / 512 * H, x1 / 512 * W, y1 / 512 * H)
            pix = page.get_pixmap(dpi=288, clip=clip)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            result = {"label": label, "box512": [x0, y0, x1, y1], "device": name, "dtype": str(dtype)}
            for tag in ("<chart2summary>", "<chart2csv>"):
                conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": tag}]}]
                text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True, do_pad=True).to(device)
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                with torch.inference_mode():
                    ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False, use_cache=True)
                gen = ids[0, inputs["input_ids"].shape[1]:]
                result[tag.strip("<>")] = processor.decode(gen, skip_special_tokens=True).strip()
                result[tag.strip("<>") + "_seconds"] = round(time.time() - t0, 2)
            out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"{file} p{page_no} fig{k} ({label}): {result['chart2summary_seconds']}s + {result['chart2csv_seconds']}s",
                  flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", action="store_true")
    ap.add_argument("--charts", action="store_true")
    ap.add_argument("--corpus", type=Path, default=Path("G:/chandan/.cache/training-corpus"))
    ap.add_argument("--out", type=Path, default=HERE / "model_outputs")    # committed: scoring re-runs without models
    ap.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    both = not (a.pages or a.charts)
    if a.pages or both:
        run_pages(a.corpus, a.out, a.questions)
    if a.charts or both:
        run_charts(a.corpus, a.out, a.questions)


if __name__ == "__main__":
    main()
