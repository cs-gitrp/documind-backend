"""
Tries the shared Space's image the way it will be used. Needs Docker; run by .github/workflows/shared-space.yml.

    python deploy/shared-space/check.py <image>

Two CPUs and 16 GB, as on the free Space, and a stand-in for the AI models, so no quota is spent.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import subprocess
import sys
import threading
import time
import uuid

NAME, PORT = "shared-space-check", 7860
NORTHWIND = "afd1dc4e-3424-5120-8616-a355c269fa5a"
KEYS = {"DOCUMIND__FAKE_LLM": "1", "DOCUMIND__LLM_PROVIDERS": "fake", "DOCUMIND__LIMITS_ENABLED": "0", "DOCUMIND__CANARY": "documind-only",
        "DISTILL_CANARY": "distill-only", "DISTILL_CODE_KEY": base64.urlsafe_b64encode(os.urandom(32)).decode()}
failed: list[str] = []


def ok(cond: bool, what: str) -> None:
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        failed.append(what)


def ask(method: str, path: str, body: dict | None = None, headers: dict | None = None, timeout: float = 120):
    link = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    link.request(method, path, json.dumps(body) if body is not None else None,
                 {"Content-Type": "application/json", "X-Client-Id": "space-check", **(headers or {})})
    return link.getresponse()


def upload(name: str, data: bytes, client: str) -> str:
    edge = uuid.uuid4().hex
    body = (f'--{edge}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{edge}--\r\n".encode()
    link = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    link.request("POST", "/api/documents/upload", body, {"Content-Type": f"multipart/form-data; boundary={edge}", "X-Client-Id": client})
    r = link.getresponse()
    text = r.read()
    if r.status != 200:
        raise RuntimeError(f"upload refused: {r.status} {text[:200]!r}")
    return json.loads(text)["id"]


def status() -> dict:
    return json.loads(ask("GET", "/_space/status").read())


def inside(*command: str) -> str:
    return subprocess.run(["docker", "exec", NAME, *command], capture_output=True, text=True).stdout


def crash(pid: str) -> None:
    done = subprocess.run(["docker", "exec", NAME, "sh", "-c", f"kill -9 {pid}"], capture_output=True, text=True)
    if done.returncode:                           # the image has no kill program, only the shell's own
        raise RuntimeError(f"could not crash process {pid}: {done.stderr}")


def main_pid(port: int) -> str:
    return inside("sh", "-c", f"grep -lz -- '^{port}$' /proc/[0-9]*/cmdline | cut -d/ -f3 | sort -n | head -1").strip()


def wait_until(what, seconds: float):
    end = time.time() + seconds
    while time.time() < end:
        try:
            if value := what():
                return value
        except (OSError, http.client.HTTPException, ValueError, KeyError):
            pass
        time.sleep(1)
    return None


def documents(client: str) -> dict[str, str]:
    return {d["id"]: d["status"] for d in json.loads(ask("GET", "/api/documents/", headers={"X-Client-Id": client}).read())}


def one_answer(client: str, question: str = "What was Northwind's revenue in Q3 2026?") -> tuple[float, float, int]:
    """Seconds to the first text and to the end, and in how many pieces it came."""
    t0, first, pieces = time.time(), None, 0
    r = ask("POST", "/api/chat/", {"query": question, "document_id": NORTHWIND, "mode": "rag"},
            {"X-Client-Id": client})
    if r.status != 200:
        raise RuntimeError(f"chat answered {r.status}")
    while chunk := r.read1(65536):
        first, pieces = first or time.time() - t0, pieces + 1
        last = chunk
    if b"__SESSION_ID__" not in last and pieces < 3:
        raise RuntimeError("the answer was cut off")
    return first or 0.0, time.time() - t0, pieces


def main(image: str) -> None:
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    t0 = time.time()
    subprocess.run(["docker", "run", "-d", "--name", NAME, "--cpus", "2", "--memory", "16g", "-p", f"{PORT}:7860",
                    *[x for k, v in KEYS.items() for x in ("-e", f"{k}={v}")], image], check=True, capture_output=True)

    def settled() -> list[dict] | None:              # all running, or one that keeps falling over: no use waiting for it
        now = list(status()["programs"].values())
        return now if all(p["state"] == "running" for p in now) or any(p["restarts"] > 2 for p in now) else None

    up = all(p["state"] == "running" for p in wait_until(settled, 240) or [{"state": "none"}])
    ok(up, f"all programs up after {time.time() - t0:.0f} s")
    if not up:
        return
    ok(json.loads(ask("GET", "/health").read())["healthy"], "DocuMind answers")
    ok(json.loads(ask("GET", "/health").read())["mcp"], "DocuMind's MCP server is on")
    ok(json.loads(ask("GET", "/v1/health").read())["ok"], "Distill answers under /v1")
    ok(bool(wait_until(lambda: documents("a").get(NORTHWIND) == "indexed", 240)), f"sample documents ready after {time.time() - t0:.0f} s")

    first, total, pieces = one_answer("a")
    ok(pieces > 5, f"an answer streams through the router: {pieces} pieces, first text {first:.1f} s, whole {total:.1f} s")
    r = ask("GET", "/_space/status", headers={"X-Forwarded-For": "203.0.113.9"})
    ok(json.loads(r.read())["your_address"] == "203.0.113.9", "a visitor's address gets through the router")

    # Keys stay apart, even for a program that goes looking.
    doc, dis, runner = main_pid(8001), main_pid(8002), "1"
    ok(bool(doc and dis and doc != dis), f"both programs found (processes {doc}, {dis})")
    for pid, whose in ((doc, "DocuMind"), (dis, "Distill"), (runner, "the runner")):
        r = subprocess.run(["docker", "exec", NAME, "cat", f"/proc/{pid}/environ"], capture_output=True, text=True)
        ok("Permission denied" in r.stderr and "CANARY" not in r.stdout, f"another program can't read {whose}'s keys")
    root = {w: subprocess.run(["docker", "exec", "-u", "0", "--privileged", NAME, "cat", f"/proc/{p}/environ"], capture_output=True,
                              text=True).stdout for w, p in (("documind", doc), ("distill", dis))}
    ok("CANARY=documind-only" in root["documind"] and "distill-only" not in root["documind"], "DocuMind was given its keys and not Distill's")
    ok("DISTILL_CANARY=distill-only" in root["distill"] and "documind-only" not in root["distill"], "Distill was given its keys and not DocuMind's")

    # A 50-page scan (pictures of pages, no text) while five people ask.
    made = subprocess.run(["docker", "exec", "-w", "/home/user/documind", NAME, ".venv/bin/python", "-c", SCAN], capture_output=True)
    pages = made.stdout[max(0, made.stdout.find(b"%PDF")):]          # the PDF library may print a line first
    ok(pages[:4] == b"%PDF", f"a scanned test file of {len(pages) / 1e6:.1f} MB")
    t_scan = time.time()
    scan = upload("scan.pdf", pages, "scanner")
    times, errors = [], []

    def person(n: int) -> None:
        for topic in TOPICS[n * 6:n * 6 + 6]:           # never the same question twice: a remembered answer costs nothing
            try:
                times.append(one_answer(f"person-{n}", f"What does the review say about {topic}?"))
            except Exception as e:  # noqa: BLE001
                errors.append(f"{type(e).__name__}: {e}")
            time.sleep(1)

    people = [threading.Thread(target=person, args=(n,)) for n in range(5)]
    [p.start() for p in people]
    [p.join() for p in people]
    firsts = sorted(t[0] for t in times)
    ok(not errors, f"5 people asked 30 questions during the scan, {len(errors)} failed {errors[:2]}")
    if firsts:
        print(f"     first text: middle {firsts[len(firsts) // 2]:.1f} s, slowest {firsts[-1]:.1f} s; alone {first:.1f} s")
    done = wait_until(lambda: documents("scanner").get(scan) in ("indexed", "failed") and documents("scanner")[scan], 600)
    ok(done == "indexed", f"the 50-page scan was read in {time.time() - t_scan:.0f} s ({done})")
    s = status()
    print("     " + json.dumps(s["machine"]))
    for name, p in s["programs"].items():
        ok(p["restarts"] == 0 and p["peak_mb"] < 0.75 * p["limit_mb"], f"{name}: peak {p['peak_mb']} MB of {p['limit_mb']}, {p['restarts']} restarts")

    # One falls over: the other doesn't notice, and a visitor who comes at that moment waits instead of seeing an error.
    crash(doc)
    ok(ask("GET", "/v1/health", timeout=5).status == 200, "DocuMind killed: Distill still answers")
    t1 = time.time()
    r = ask("GET", "/health")
    ok(r.status == 200, f"a visitor at that moment waited {time.time() - t1:.0f} s and got an answer ({r.status})")
    ok(bool(wait_until(lambda: status()["programs"]["documind"]["restarts"] == 1, 10)), "the restart is reported")
    ok(NORTHWIND in documents("a") and scan in documents("scanner"), "documents are still there after it")
    crash(dis)
    t1 = time.time()
    code = ask("GET", "/v1/health", timeout=10).status
    ok(code in (502, 503) and time.time() - t1 < 3, f"Distill killed: {code} at once ({time.time() - t1:.1f} s), so its callers can go elsewhere")
    ok(bool(wait_until(lambda: ask("GET", "/v1/health").status == 200, 60)), "Distill is back by itself")

    t1 = time.time()
    subprocess.run(["docker", "stop", "-t", "40", NAME], capture_output=True)
    state = json.loads(subprocess.run(["docker", "inspect", NAME, "--format", "{{json .State}}"], capture_output=True, text=True).stdout)
    ok(state["ExitCode"] == 0, f"stops cleanly in {time.time() - t1:.0f} s (exit code {state['ExitCode']})")


TOPICS = """revenue|gross margin|operating costs|new customers|customer churn|hiring|the Lisbon office|warehouse automation|late
deliveries|supplier prices|currency effects|cash at the end of the quarter|debt|the outlook for Q4|product returns|marketing spend|the sales
team|average order size|software costs|energy use|security incidents|training of staff|the largest customer|delivery times|the board's
decisions|insurance|open risks|competitors|investments|dividends""".replace("\n", " ").split("|")

SCAN = """
import sys, fitz
src = fitz.open("evals/benchmark/corpus/nist-csf-2.0.pdf"); out = fitz.open()
for n in range(50):
    page = src[n % len(src)]
    pic = page.get_pixmap(dpi=110).tobytes("jpeg", jpg_quality=60)
    out.new_page(width=page.rect.width, height=page.rect.height).insert_image(page.rect, stream=pic)
sys.stdout.buffer.write(out.tobytes())
"""

if __name__ == "__main__":
    try:
        main(sys.argv[1])
    finally:
        log = subprocess.run(["docker", "logs", NAME], capture_output=True, text=True, errors="replace").stdout.splitlines()
        print("\n--- log\n" + "\n".join(log if failed else [x for x in log if "[space]" in x])[-12000:])
        subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    print(f"\n{len(failed)} failed" if failed else "\nall checks passed")
    sys.exit(1 if failed else 0)
