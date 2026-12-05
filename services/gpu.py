"""
GPU gateway: run short bursts on the Space's ZeroGPU, fall back to CPU (docs/product/TRD.md §3).

Measured on 3 Dec 2026: a plain FastAPI route can call a @spaces.GPU function; the GPU is an
RTX PRO 6000 Blackwell slice (48 GB); quota is charged by real GPU time (~5 min/day on a free
account), but a call is refused when its *declared* duration exceeds what's left. So:

* declare GPU tasks at import time (ZeroGPU registers them at startup) with a tight duration;
* import heavy libraries (torch …) inside the task, never at module top;
* every call has a CPU fallback, used when there's no GPU, the daily budget is spent,
  or ZeroGPU refuses.

    @gpu_task(duration=30)
    def parse_pages(images): ...            # runs on the GPU when it can

    text = parse_pages(images, fallback=parse_pages_cpu)
"""

from __future__ import annotations

import functools
import logging
import os
import time
from collections.abc import Callable
from typing import Any

from services import features, quota

logger = logging.getLogger(__name__)

try:  # only present on Hugging Face Spaces
    import spaces as _spaces  # type: ignore[import-not-found]
except ImportError:  # local runs, CI
    _spaces = None


class GpuUnavailable(RuntimeError):
    pass


def on_zerogpu() -> bool:
    return _spaces is not None and os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "true")


def available() -> bool:
    return on_zerogpu() and features.enabled("gpu")


STATUS: dict[str, Any] = {"calls": 0, "fallbacks": 0, "last_error": None}


def gpu_task(duration: int, background: bool = False) -> Callable:
    """Declare a GPU function. Call it with fallback=<cpu function> to stay usable without a GPU.
    background=True: work nobody is waiting for, held to the background share of the daily budget."""

    def deco(fn: Callable) -> Callable:
        wrapped = _spaces.GPU(duration=duration)(fn) if on_zerogpu() else None

        @functools.wraps(fn)
        def call(*args, fallback: Callable | None = None, **kwargs):
            if wrapped is not None and features.enabled("gpu") and quota.allow("gpu_seconds", duration, background=background):
                t0 = time.monotonic()
                try:
                    STATUS["calls"] += 1
                    return wrapped(*args, **kwargs)
                except Exception as e:  # noqa: BLE001 — quota refusals, queue timeouts, CUDA errors
                    STATUS["last_error"] = f"{type(e).__name__}: {str(e)[:200]}"
                    logger.warning("gpu task %s failed (%s); falling back", fn.__name__, STATUS["last_error"])
                finally:
                    quota.add("gpu_seconds", time.monotonic() - t0)
            if fallback is None:
                raise GpuUnavailable(f"{fn.__name__} needs a GPU and none is available today")
            STATUS["fallbacks"] += 1
            return fallback(*args, **kwargs)

        call.gpu_function = wrapped  # type: ignore[attr-defined]
        return call

    return deco


def status() -> dict:
    return {"zerogpu": on_zerogpu(), "enabled": available(), **STATUS}
