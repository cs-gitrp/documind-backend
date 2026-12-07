"""
Uploaded files are untrusted: read them in a child process, so a hostile or broken file can't take the API down.

A PDF parser can be made to hang, a DOCX is a zip that can expand to gigabytes, and a "document" can claim
millions of pages. In the API process any of these stalls or kills every visitor's requests. Here the parse
runs in a separate process with:

  PARSE_TIMEOUT_SECONDS  (180)   wall-clock limit; the child is killed after it
  PARSE_MEMORY_MB        (2048)  address-space limit for the child (Linux: the Space and Docker; no-op on Windows)
  PARSE_MAX_PAGES        (2000)  more pages is refused before anything is read
  PARSE_MAX_CHARS        (20M)   more extracted text is refused (a text bomb would also swamp the index)

A refusal raises FileRefused with a reason worth showing the user. PARSE_ISOLATED=0 parses in-process
(the test suite, where a child per upload would only be slow).
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

TIMEOUT_S = float(os.getenv("PARSE_TIMEOUT_SECONDS", "180"))
MEMORY_MB = int(os.getenv("PARSE_MEMORY_MB", "2048"))
MAX_PAGES = int(os.getenv("PARSE_MAX_PAGES", "2000"))
MAX_CHARS = int(os.getenv("PARSE_MAX_CHARS", str(20_000_000)))
ROOT = Path(__file__).resolve().parents[1]


class FileRefused(ValueError):
    """The file can't be read safely; the message says why, in words for the user."""


def isolated() -> bool:
    return os.getenv("PARSE_ISOLATED", "1") != "0"


def _call(target: str, args: list):
    module, name = target.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)(*args)


def run(target: str, *args):
    """Call `module.function(*args)` in a fresh Python process under the limits and return its result.

    A plain subprocess (`python -m services.safe_parse`), not multiprocessing: spawn would re-import the parent's
    entry script in the child (on the Space that's app.py, which loads Gradio and ZeroGPU), and fork copies a
    multithreaded server. The child imports only what the target needs; arguments and result travel as JSON."""
    if not isolated():
        return _call(target, list(args))
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "services.safe_parse", target], input=json.dumps(list(args)),
            capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT_S, cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.TimeoutExpired:
        raise FileRefused(f"This file took longer than {TIMEOUT_S:.0f} s to read, so it was stopped.") from None
    try:
        status, value = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else (None, None)
    except (json.JSONDecodeError, ValueError):
        status, value = None, None
    if status is None:                                   # the child died: memory limit, a crash in a C parser
        raise FileRefused("This file couldn't be read: the reader stopped "
                          f"(exit code {proc.returncode}). It may be damaged or too large to open.")
    if status == "refused":
        raise FileRefused(value)
    if status == "error":
        raise RuntimeError(value)
    return value


def _child_main(target: str) -> None:
    """Entry point of the child process: limit memory first, then parse, then print one JSON line."""
    if MEMORY_MB > 0 and sys.platform.startswith("linux"):
        import resource

        cap = MEMORY_MB * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    # Run as `-m`, this file is __main__; the parsers import it as services.safe_parse, a second copy with its own
    # FileRefused class. Catch that one.
    from services.safe_parse import FileRefused as Refused

    try:
        out = ["ok", _call(target, json.loads(sys.stdin.read()))]
    except Refused as e:
        out = ["refused", str(e)]
    except MemoryError:
        out = ["refused", "This file needs more memory to read than DocuMind allows."]
    except BaseException as e:  # noqa: BLE001 — report anything; the parent decides
        out = ["error", f"{type(e).__name__}: {e}"[:300]]
    sys.stdout.write("\n" + json.dumps(out) + "\n")
    sys.stdout.flush()


def check_pages(n: int) -> None:
    if n > MAX_PAGES:
        raise FileRefused(f"This file has {n:,} pages; DocuMind reads up to {MAX_PAGES:,}.")


def check_text(page_texts: list[dict]) -> None:
    total = sum(len(p.get("text") or "") for p in page_texts)
    if total > MAX_CHARS:
        raise FileRefused(f"This file holds {total:,} characters of text; DocuMind reads up to {MAX_CHARS:,}.")


if __name__ == "__main__":
    _child_main(sys.argv[1])
