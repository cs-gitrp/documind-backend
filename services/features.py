"""
Feature flags (docs/product/TRD.md §5.4).

2.0 features merge to main as soon as they're tested, switched off until both the API and
the web app are live; then the flag's default flips. FEATURE_<NAME>=1/0 overrides a default
(e.g. FEATURE_BRIEF=1 on a preview deployment). The web app reads GET /api/features and
hides anything the backend can't serve today.
"""

from __future__ import annotations

import os

# name -> default. Keep names short; they appear in env vars and the UI.
DEFAULTS: dict[str, bool] = {
    "artifacts": True,       # artifact store + jobs (foundation, needed by most features)
    "gpu": True,             # use ZeroGPU when the host has it (falls back to CPU otherwise)
}


def enabled(name: str) -> bool:
    env = os.getenv(f"FEATURE_{name.upper()}")
    if env is not None and env.strip() != "":
        return env.strip().lower() in ("1", "true", "yes", "on")
    return DEFAULTS.get(name, False)


def snapshot() -> dict[str, bool]:
    names = set(DEFAULTS) | {k.removeprefix("FEATURE_").lower() for k in os.environ if k.startswith("FEATURE_")}
    return {n: enabled(n) for n in sorted(names)}


def register(name: str, default: bool = False) -> None:
    """Features declare their flag at import, so /api/features lists them even when off."""
    DEFAULTS.setdefault(name, default)
