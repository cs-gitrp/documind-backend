"""
Send the tested files to the shared Space and wait until every program answers.

    python deploy/shared-space/upload.py cs-hug/distill
    python deploy/shared-space/upload.py cs-hug/distill --back <folder with the old files>

Uses the Hugging Face login of this machine. One commit, one rebuild. It never pauses, restarts, renames or changes the
hardware of the Space: a free Docker Space that stops for good can't be had again.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

HERE = Path(__file__).resolve().parent
FILES = ("Dockerfile", "README.md", "Caddyfile", "programs.toml", "guard.py", "run.py", "prefetch.py")


def fetch(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("space")
    ap.add_argument("--back", type=Path, help="send the files of this folder instead (Dockerfile, README.md)")
    args = ap.parse_args()
    api = HfApi()
    before = api.get_space_runtime(args.space)
    if before.requested_hardware != "cpu-basic" or before.stage not in ("RUNNING", "SLEEPING", "RUNNING_BUILDING", "BUILD_ERROR", "RUNTIME_ERROR"):
        sys.exit(f"The Space is {before.stage} on {before.requested_hardware}: look at it before sending anything.")
    if args.back:
        files, label = {n: args.back / n for n in ("Dockerfile", "README.md")}, "back to the earlier image"
    else:
        dirty = subprocess.run(["git", "status", "--porcelain", "."], cwd=HERE, capture_output=True, text=True).stdout
        if dirty:
            sys.exit("Commit first: only what was tested is sent.\n" + dirty)
        at = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        files, label = {n: HERE / n for n in FILES}, f"deploy {at}"
    sent = api.create_commit(args.space, repo_type="space", commit_message=label,
                             operations=[CommitOperationAdd(n, p.read_bytes().replace(b"\r\n", b"\n")) for n, p in files.items()])
    print(f"sent {len(files)} files ({sent.oid[:8]}); it was {before.stage}", flush=True)

    base, t0, last = "https://" + args.space.replace("/", "-") + ".hf.space", time.time(), ""
    while time.time() - t0 < 1500:
        time.sleep(10)
        run = api.get_space_runtime(args.space)
        if run.stage != last:
            last = run.stage
            print(f"{time.time() - t0:5.0f} s  {last}", flush=True)
        if last in ("BUILD_ERROR", "CONFIG_ERROR", "RUNTIME_ERROR"):
            return 1
        if last == "RUNNING" and run.raw.get("sha", sent.oid) == sent.oid:
            if args.back:
                return 0
            try:
                programs = fetch(f"{base}/_space/status")["programs"]
                if all(p["state"] in ("running", "off") for p in programs.values()):
                    print(json.dumps(fetch(f"{base}/_space/status"), indent=1))
                    return 0
            except (OSError, ValueError, KeyError):
                pass
    print("still not ready after 25 minutes")
    return 1


if __name__ == "__main__":
    sys.exit(main())
