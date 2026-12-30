"""
Visuals 2 images: AI illustrations for generated pages, and pictures asked for in chat ("draw an image of …").

An image never carries facts. Image models make up details and garble text, so the facts stay in the cited,
checked parts (diagrams, pages); an image is decoration and is always labelled "AI illustration, not from the
document".

Where images are made (zero cost), in IMAGE_PROVIDERS order (default "cloudflare,zerogpu,hf"):
  cloudflare  FLUX.1-schnell on Cloudflare Workers AI (CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN, a token limited
           to Workers AI). Free plan: 10,000 neurons a day; past that the call fails, it never bills. Only the short
           drawing prompt goes to Cloudflare, never document text. The model takes no size, so its square picture
           is cropped to 16:9 here.
  zerogpu  FLUX.1-schnell (Apache-2.0, 4 steps) on the Space's own GPU, through services/gpu.py. Prompts never
           leave the server. Needs measuring on the Space: the model loads inside the GPU call.
  hf       the same model on Hugging Face's own inference service, with the Space's token (IMAGES_HF_TOKEN, else
           DOCUMIND_DATA_TOKEN): prompts stay with Hugging Face, which already hosts DocuMind. Free monthly credits.
Neither is available on a laptop without a token; then pages are made without the illustration, with a note.

Safety:
  - a page's picture is prompted from its title only (already checked), never from document passages, so a
    poisoned passage can't steer it; a chat request is prompted from the user's own words;
  - prompts are screened (injection scanner + a list of unsafe subjects) and wrapped in a fixed, neutral style;
  - the output goes through an image safety classifier (Falconsai/nsfw_image_detection) and is dropped if flagged;
    for Cloudflare it runs here as ONNX on the CPU (services/image_safety.py), and an image it can't check is never shown;
  - a daily allowance (quota "images", 40; QUOTA_IMAGES overrides) caps use of the free quota.

Off until measured on the Space: FEATURE_PAGE_IMAGES=1 switches it on (dark launch, like the page reader).
"""

from __future__ import annotations

import base64
import io
import logging
import os
import re

from services import features, gpu, quota

logger = logging.getLogger(__name__)
features.register("page_images", default=False)

MODEL = os.getenv("ILLUSTRATION_MODEL", "black-forest-labs/FLUX.1-schnell")
SAFETY_MODEL = os.getenv("ILLUSTRATION_SAFETY_MODEL", "Falconsai/nsfw_image_detection")
LABEL = "AI illustration, not from the document"
WIDTH, HEIGHT, STEPS = 1024, 576, 4


# Said as what the picture is, not what it isn't: FLUX.1-schnell ignores "no text", and it spells out a title it is
# given ("How the Lease Ends"). Measured 30 Dec 2026 with OCR: "No text… Subject: <title>" put words in 3 of 6 pictures;
# this style with the title as a lowercase idea (prompt_for_page) in 1 of 9, which _has_writing then catches.
STYLE = ("A wordless editorial illustration in flat vector style: calm abstract shapes and soft gradients, muted palette "
         "with warm orange accents, generous negative space. Purely pictorial, a single symbolic scene with no writing "
         "anywhere, no faces.")
_UNSAFE = re.compile(
    r"\b(nude|naked|nsfw|sex\w*|porn\w*|erotic\w*|gore|gory|blood\w*|corpse\w*|dead bod\w*|weapons?|guns?|rifles?|"
    r"bombs?|kill\w*|murder\w*|suicid\w*|self[- ]harm|drugs?|cocaine|heroin|terror\w*|swastika|nazi\w*|beheading|"
    r"child\w* (abuse|nude)|minor)\b",
    re.I,
)
_IMAGE_ASK = re.compile(
    r"\b(draw|generate|create|make|paint|sketch|render|illustrate)\b.{0,20}\b(an? |the |me an? )?(image|picture|"
    r"illustration|drawing|painting|artwork|cover image|poster image)\b",
    re.I,
)


class ImageUnavailable(Exception):
    """No image this time; the message says why (shown as a note, never an error)."""


def wants_image(question: str) -> bool:
    return bool(_IMAGE_ASK.search(question))


def _screen(text: str) -> str:
    from services.injection import scan

    clean = " ".join(re.sub(r"[^\w\s,.'-]", " ", text).split())[:160]
    if not clean:
        raise ImageUnavailable("There was nothing to draw.")
    if _UNSAFE.search(clean) or scan(clean).flagged:
        raise ImageUnavailable("DocuMind doesn't draw that subject.")
    return clean


def prompt_for_page(title: str) -> str:
    idea = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", _screen(title))).strip().lower()   # a theme, not words to letter
    return f"{STYLE} A quiet scene that evokes {idea}."


def prompt_for_request(question: str) -> str:
    subject = re.sub(r"^.*?\b(image|picture|illustration|drawing|painting|artwork) of\b", "", question, flags=re.I)
    return f"{STYLE} Subject: {_screen(subject or question)}."


# ── Providers ──

def _webp(image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="WEBP", quality=82, method=4)
    return buf.getvalue()


def _flux_gpu(prompt: str, seed: int) -> bytes:
    import torch
    from diffusers import FluxPipeline
    from transformers import pipeline

    pipe = FluxPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
    image = pipe(prompt, width=WIDTH, height=HEIGHT, num_inference_steps=STEPS, guidance_scale=0.0, max_sequence_length=256,
                 generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    verdict = pipeline("image-classification", model=SAFETY_MODEL, device=0)(image)
    if any(v["label"].lower() == "nsfw" and v["score"] > 0.5 for v in verdict):
        return b""
    return _webp(image)


flux_on_gpu = gpu.gpu_task(duration=int(os.getenv("ILLUSTRATION_SECONDS", "40")), background=True)(_flux_gpu)


def _hf_token() -> str | None:
    return (os.getenv("IMAGES_HF_TOKEN") or os.getenv("DOCUMIND_DATA_TOKEN") or "").strip() or None


def _flux_hf(prompt: str, seed: int) -> bytes:
    from huggingface_hub import InferenceClient

    client = InferenceClient(token=_hf_token(), timeout=60)
    image = client.text_to_image(prompt, model=MODEL, width=WIDTH, height=HEIGHT, num_inference_steps=STEPS, seed=seed)
    data = _webp(image)
    verdict = client.image_classification(data, model=SAFETY_MODEL)
    if any(getattr(v, "label", "").lower() == "nsfw" and getattr(v, "score", 0) > 0.5 for v in verdict):
        return b""
    return data


CLOUDFLARE_MODEL = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")


def _cloudflare_keys() -> tuple[str, str] | None:
    account, token = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip(), os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    return (account, token) if account and token else None


def _to_wide(image):
    """Centre-crop to WIDTH:HEIGHT (16:9), then size it to WIDTH x HEIGHT."""
    from PIL import Image

    w, h = image.size
    target = WIDTH / HEIGHT
    if w / h > target:
        cw = round(h * target)
        image = image.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h))
    else:
        ch = round(w / target)
        image = image.crop((0, (h - ch) // 2, w, (h - ch) // 2 + ch))
    return image.resize((WIDTH, HEIGHT), Image.LANCZOS)


TRIES = 3   # draws per picture on Cloudflare when one comes back with writing in it (~58 neurons each)


def _has_writing(image) -> bool:
    """Words in the picture, read by the OCR the server already has. Image models make up words, and a made-up word
    in a document app reads as a fact. Checked on the uncropped square, so words cut by the crop still count."""
    import numpy as np

    from services import pages

    try:
        res = pages._run(np.asarray(image.convert("RGB")))
    except Exception as e:  # noqa: BLE001 — the OCR is a quality check, not the safety check: carry on without it
        logger.warning("writing check failed: %s", str(e)[:200])
        return False
    return any(float(s) > 0.6 and len(t.strip()) >= 3 for t, s in zip(res.txts or [], res.scores or []))


def _flux_cloudflare(prompt: str, seed: int) -> bytes:
    import httpx
    from PIL import Image

    from services import image_safety

    account, token = _cloudflare_keys()
    for _ in range(TRIES):
        # no seed: the model's live schema refuses it ("Additional properties '/seed' not allowed", 30 Dec 2026),
        # so each try draws a different picture
        r = httpx.post(f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{CLOUDFLARE_MODEL}",
                       headers={"Authorization": f"Bearer {token}"}, json={"prompt": prompt, "steps": STEPS},
                       timeout=60)
        r.raise_for_status()                # 429 or 4xx once the day's free neurons are used up: the next provider
        square = Image.open(io.BytesIO(base64.b64decode(r.json()["result"]["image"]))).convert("RGB")
        if _has_writing(square):
            logger.info("illustration had writing in it; drawing again")
            continue
        image = _to_wide(square)
        if not image_safety.is_safe(image):  # raises if the check can't run: then nothing is shown
            return b""
        return _webp(image)
    raise RuntimeError(f"every one of {TRIES} pictures had writing in it")


def providers() -> list[str]:
    names = [p.strip() for p in os.getenv("IMAGE_PROVIDERS", "cloudflare,zerogpu,hf").split(",") if p.strip()]
    ready = {"cloudflare": bool(_cloudflare_keys()), "zerogpu": gpu.available(), "hf": bool(_hf_token())}
    return [p for p in names if ready.get(p)]


def available() -> bool:
    return features.enabled("page_images") and bool(providers())


def generate(prompt: str, seed: int = 7) -> str:
    """A data: URI (WebP) for the prompt, or ImageUnavailable with a reason to show."""
    if not features.enabled("page_images"):
        raise ImageUnavailable("AI illustrations aren't switched on on this server yet.")
    chain = providers()
    if not chain:
        raise ImageUnavailable("No image service is set up on this server.")
    if not quota.allow("images", 1, background=True):
        raise ImageUnavailable("Today's free illustrations are used up; they reset at 00:00 UTC.")
    for name in chain:
        try:
            make = {"cloudflare": _flux_cloudflare, "zerogpu": flux_on_gpu, "hf": _flux_hf}[name]
            data = make(prompt, seed)
        except Exception as e:  # noqa: BLE001 — quota refusals, timeouts, provider errors: try the next one
            logger.warning("illustration via %s failed: %s", name, str(e)[:200])
            continue
        quota.add("images", 1)
        if not data:
            raise ImageUnavailable("The picture didn't pass the safety check, so it isn't shown.")
        return "data:image/webp;base64," + base64.b64encode(data).decode()
    raise ImageUnavailable("The image service is busy right now.")


# ── "draw an image of …" in chat: an artifact with the picture ──

def _check_params(params: dict) -> str | None:
    return None if 3 <= len(str(params.get("prompt", ""))) <= 300 else "Say what to draw."


def _register() -> None:
    from services import artifacts, jobs

    @artifacts.register("illustration", version="1", feature="page_images", check_params=_check_params)
    def build_illustration(doc, params, report):
        report("Drawing", 20)
        try:
            image = generate(prompt_for_request(params["prompt"]))
        except ImageUnavailable as e:
            raise jobs.UserFacingError(str(e)) from e
        return jobs.BuildOutput(payload={"image": image, "label": LABEL, "subject": params["prompt"]}, models=[MODEL])


_register()
