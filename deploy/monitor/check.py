"""
Live checks of DocuMind (the Space API and the Vercel web app), run by .github/workflows/monitor.yml.

    python deploy/monitor/check.py            # every 15 min: no LLM call
    python deploy/monitor/check.py --answer   # daily: also one real question (about 2k tokens of free quota)

Exits 1 with a one-line reason per failed check; the workflow turns that into an "incident" issue. Standard
library only, so the workflow needs no installs. A sleeping Space (free tier, after 48 h idle) is woken and
given up to 4 minutes before it counts as down.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

API = os.getenv("MONITOR_API", "https://cs-hug-documind.hf.space").rstrip("/")
WEB = os.getenv("MONITOR_WEB", "https://documind-ai-ashy-ten.vercel.app").rstrip("/")
NORTHWIND = "afd1dc4e-3424-5120-8616-a355c269fa5a"     # the shared demo document
CLIENT = "monitor-github-actions"
UA = "DocuMind-monitor/1.0 (+https://github.com/cs-gitrp/documind-backend)"


def get(url: str, timeout: float = 30, data: bytes | None = None, headers: dict | None = None):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": UA, "X-Client-Id": CLIENT, **(headers or {})})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.headers, r.read(), time.monotonic() - t0


def wake() -> tuple[bool, str]:
    """The API's /health, waiting out a cold start."""
    deadline = time.monotonic() + 240
    last = ""
    while time.monotonic() < deadline:
        try:
            status, _, body, secs = get(f"{API}/health", timeout=60)
            h = json.loads(body)
            if status == 200 and h.get("healthy"):
                p = h.get("persistence") or {}
                if p.get("enabled") and p.get("last_error"):
                    return False, f"API healthy but dataset sync failing: {p['last_error']}"
                return True, f"API healthy in {secs:.1f}s"
            last = f"health said {h}"
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(15)
    return False, f"API not healthy after 4 min ({last})"


def checks(answer: bool) -> list[tuple[bool, str]]:
    out = [wake()]
    if not out[0][0]:
        return out

    try:
        _, _, body, _ = get(f"{API}/api/documents/")
        demo = [d for d in json.loads(body) if d["id"] == NORTHWIND]
        out.append((bool(demo) and demo[0]["status"] == "indexed",
                    "demo document indexed" if demo and demo[0]["status"] == "indexed" else f"demo document missing or not indexed: {demo}"))
    except Exception as e:  # noqa: BLE001
        out.append((False, f"documents list failed: {e}"))

    try:
        _, _, body, _ = get(f"{API}/api/search/?q=northwind")
        found = json.loads(body).get("documents", [])
        out.append((any(d.get("id") == NORTHWIND for d in found), f"search finds the demo document ({len(found)} hits)"))
    except Exception as e:  # noqa: BLE001
        out.append((False, f"search failed: {e}"))

    try:
        status, headers, body, secs = get(f"{WEB}/")
        csp = headers.get("Content-Security-Policy", "")
        ok = status == 200 and b"DocuMind" in body
        out.append((ok, f"web app served in {secs:.1f}s" if ok else f"web app returned {status}"))
        # the CSP arrives with the security-headers release; until then this only reports
        out.append((True, "web app sends a CSP with a nonce" if "nonce-" in csp else "web app has no CSP yet (not a failure)"))
    except Exception as e:  # noqa: BLE001
        out.append((False, f"web app unreachable: {e}"))

    if answer:
        try:
            q = json.dumps({"query": "What was Northwind's revenue in Q3 2026?", "document_id": NORTHWIND, "mode": "rag"}).encode()
            _, _, body, secs = get(f"{API}/api/chat/", timeout=120, data=q, headers={"Content-Type": "application/json"})
            text = body.decode("utf-8", "replace")
            ok = "48.2" in text and "__SOURCES__" in text
            out.append((ok, f"a real question was answered with sources in {secs:.1f}s" if ok
                        else f"the test question got an unexpected answer: {text[:200]!r}"))
        except Exception as e:  # noqa: BLE001
            out.append((False, f"chat failed: {e}"))
    return out


def main() -> int:
    results = checks("--answer" in sys.argv)
    for ok, what in results:
        print(("PASS " if ok else "FAIL ") + what, flush=True)
    failed = [what for ok, what in results if not ok]
    if failed and os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write("failures<<EOF\n" + "\n".join(failed) + "\nEOF\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
