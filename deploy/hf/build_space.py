"""
Assemble the Hugging Face Space for DocuMind from the committed code.

    python deploy/hf/build_space.py <out_dir> [--ref HEAD]

Takes the files tracked at <ref> (never untracked files such as .env or data/), drops
what the Space doesn't run (tests, CI, other deploy kits, Docker files), and writes:

* README.md: the Space config header (Gradio on ZeroGPU, Python 3.12, entry app.py)
* requirements.txt: ours minus the packages the Spaces platform manages itself
  (gradio, spaces, huggingface_hub; pinning those breaks the Space runtime), plus requirements-gpu.txt
  (torch + transformers for the GPU tasks; the API process itself never imports them)

Used for the first manual upload and by .github/workflows/deploy-space.yml.
"""

from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GRADIO_VERSION = "6.33.0"     # must stay < 7: the `spaces` ZeroGPU patches apply only to Gradio 6
SKIP_PREFIXES = ("tests/", ".github/", "deploy/", "docs/", "docker-compose", "Dockerfile", "requirements-dev", "requirements-eval", "requirements-scale",
                 "requirements-gpu")
PLATFORM_MANAGED = ("gradio", "spaces", "huggingface_hub", "huggingface-hub")
# Spaces install gradio[mcp], which pins mcp<2. Our pinned MCP 2.x is left out of requirements and
# installed by app.py at startup from .space-mcp-version (see app._ensure_mcp2).
INSTALLED_AT_STARTUP = ("mcp",)
# Pins gradio[mcp] 6.x can't accept (it caps pydantic at 2.12.x): left unpinned so the platform's
# resolver picks a compatible version. Everything we use works on pydantic >= 2.12.
RELAXED = ("pydantic",)

SPACE_README = f"""---
title: DocuMind
emoji: 📚
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: {GRADIO_VERSION}
app_file: app.py
python_version: "3.12"
short_description: RAG + agent API with evals, MCP and injection defense
startup_duration_timeout: 30m
pinned: false
---

# DocuMind backend

API for [DocuMind](https://documind-ai-ashy-ten.vercel.app): hybrid retrieval with reranking, a LangGraph
agent that verifies its own claims, an MCP server, prompt-injection defense, and a public benchmark.

Source, benchmarks and docs: [github.com/cs-gitrp/documind-backend](https://github.com/cs-gitrp/documind-backend).
This Space is deployed automatically from `main`; edit code there, not here.
"""


def tracked_files(ref: str) -> zipfile.ZipFile:
    blob = subprocess.run(["git", "archive", "--format=zip", ref], cwd=ROOT, capture_output=True, check=True).stdout
    return zipfile.ZipFile(io.BytesIO(blob))


def _name(line: str) -> str:
    return line.split("==")[0].split(">=")[0].split("#")[0].strip().lower().replace("_", "-")


def space_requirements(text: str) -> str:
    drop = {p.replace("_", "-") for p in PLATFORM_MANAGED + INSTALLED_AT_STARTUP}
    keep = []
    for line in text.splitlines():
        name = _name(line)
        if name and name in drop:
            continue
        keep.append(f"{name}>=2.12" if name in RELAXED else line)
    return "\n".join(keep).rstrip() + "\n"


def mcp_version(text: str) -> str:
    for line in text.splitlines():
        if _name(line) == "mcp" and "==" in line:
            return line.split("==")[1].split("#")[0].strip()
    raise SystemExit("requirements.txt must pin mcp==<version>")


def build(out: Path, ref: str) -> list[str]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    written = []
    with tracked_files(ref) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or name.startswith(SKIP_PREFIXES) or name == "README.md":
                continue
            data = z.read(info)
            if name == "requirements.txt":
                text = data.decode("utf-8")
                if "requirements-gpu.txt" in z.namelist():
                    text = text.rstrip() + "\n\n" + z.read("requirements-gpu.txt").decode("utf-8")
                (out / ".space-mcp-version").write_text(mcp_version(text) + "\n", encoding="utf-8")
                written.append(".space-mcp-version")
                data = space_requirements(text).encode("utf-8")
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            written.append(name)
    (out / "README.md").write_text(SPACE_README, encoding="utf-8")
    if "app.py" not in written:
        raise SystemExit("app.py is not committed at this ref; commit it before building the Space.")
    return written + ["README.md"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ref", default="HEAD")
    args = ap.parse_args()
    files = build(Path(args.out), args.ref)
    print(f"built Space in {args.out}: {len(files)} files")


if __name__ == "__main__":
    main()
