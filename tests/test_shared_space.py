"""The runner of the shared Space (deploy/shared-space/run.py): keys stay apart, and a program that fails is started again."""

import importlib.util
import os
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1] / "deploy" / "shared-space"
spec = importlib.util.spec_from_file_location("shared_space_run", KIT / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
PROGRAMS = tomllib.loads((KIT / "programs.toml").read_text(encoding="utf-8"))

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="process groups and /proc")

SPACE = {"PATH": "/bin", "HOME": "/home/user", "SPACE_ID": "me/space", "DOCUMIND__GROQ_API_KEY": "documind-groq",
         "DOCUMIND__DISTILL_API_KEY": "documind-to-distill", "DISTILL_APPS": "apps", "DISTILL__GROQ_API_KEY": "distill-groq"}


def test_each_program_sees_only_its_own_keys():
    documind = run.environment(PROGRAMS["documind"], SPACE)
    distill = run.environment(PROGRAMS["distill"], SPACE)
    router = run.environment(PROGRAMS["router"], SPACE)
    assert documind["GROQ_API_KEY"] == "documind-groq" and documind["DISTILL_API_KEY"] == "documind-to-distill"
    assert distill["GROQ_API_KEY"] == "distill-groq" and distill["DISTILL_APPS"] == "apps"
    assert not {"DISTILL_APPS", "distill-groq"} & (set(documind) | set(documind.values()))
    assert not {"documind-groq", "documind-to-distill"} & set(distill.values())
    assert set(router) == {"PATH", "HOME", "PYTHONUNBUFFERED"}
    assert not any("__" in name for env in (documind, distill, router) for name in env)


def test_every_program_is_limited_and_the_router_knows_its_port():
    door = (KIT / "Caddyfile").read_text(encoding="utf-8")
    for name, p in PROGRAMS.items():
        assert p["memory_mb"] > 0, name
        if "port" in p:
            assert f"127.0.0.1:{p['port']}" in door and str(p["port"]) in p["command"], name
    assert f"127.0.0.1:{run.STATUS_PORT}" in door
    assert sum(p["memory_mb"] for p in PROGRAMS.values()) < 16_000


def test_memory_counts_the_program_and_its_children(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sysconf", lambda _name: 4096, raising=False)

    def process(pid, session, pages, name="python (x) y"):
        (tmp_path / str(pid)).mkdir()
        fields = ["S", "1", str(session), str(session)] + ["0"] * 17 + [str(pages)] + ["0"] * 5
        (tmp_path / str(pid) / "stat").write_text(f"{pid} ({name}) " + " ".join(fields))

    process(10, 10, 1000)
    process(11, 10, 500)
    process(20, 20, 9999)
    assert run.resident_mb(10, tmp_path) == pytest.approx(1500 * 4096 / 1e6)
    assert run.resident_mb(99, tmp_path) == 0


@linux
@pytest.mark.parametrize("code, limit, reason", [
    ("raise SystemExit(3)", 500, "exit code 3"),
    ("x = bytearray(200_000_000)\nimport time; time.sleep(60)", 100, "its limit is 100 MB"),
])
def test_a_program_that_fails_is_started_again(monkeypatch, tmp_path, code, limit, reason):
    monkeypatch.setattr(run, "CHECK_SECONDS", 0.2)
    stop = threading.Event()
    p = run.Program("test", {"command": [sys.executable, "-c", code], "cwd": str(tmp_path), "memory_mb": limit}, stop)
    p.start()
    end = time.time() + 20
    while p.restarts < 1 and time.time() < end:
        time.sleep(0.1)
    stop.set()
    p.join(20)
    assert p.restarts >= 1 and reason in p.last_reason
    assert p.process.poll() is not None and not p.is_alive()


@linux
def test_a_lower_priority_program_starts_while_the_runner_hides_its_keys(tmp_path):
    """29 Dec 2026: with /proc closed, a step taken between fork and exec failed and Distill never started."""
    (tmp_path / "hello.py").write_text("import os\nprint('nice', os.nice(0), 'oom', open('/proc/self/oom_score_adj').read().strip())")
    code = f"""
import sys, threading, time
sys.path.insert(0, {str(KIT)!r})
import guard, run
assert guard.close_proc()
p = run.Program("test", {{"command": [sys.executable, {str(KIT / "guard.py")!r}, "hello"], "cwd": {str(tmp_path)!r}, "memory_mb": 500,
                          "nice": 10}}, stop := threading.Event())
p.start()
end = time.time() + 15
while p.restarts < 1 and time.time() < end: time.sleep(0.1)
stop.set(); p.join(10); print(p.last_reason)
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout
    assert "[test] nice 10 oom 500" in out and "exit code 0" in out, out


@linux
def test_a_program_that_cannot_start_does_not_end_the_runner(tmp_path):
    stop = threading.Event()
    p = run.Program("test", {"command": ["/no/such/program"], "cwd": str(tmp_path), "memory_mb": 10}, stop)
    p.start()
    end = time.time() + 10
    while p.restarts < 1 and time.time() < end:
        time.sleep(0.1)
    assert p.is_alive() and "could not be started" in p.last_reason
    stop.set()
    p.join(10)
    assert not p.is_alive()


def test_a_switched_off_program_is_not_started_and_its_port_says_where_it_is():
    import http.client

    assert run.switched_off({"SPACE_OFF": " documind , other"}) == {"documind", "other"} and run.switched_off({}) == set()
    server = run.stand_in("documind", {**PROGRAMS["documind"], "port": 0})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for method in ("GET", "POST"):
            link = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            link.request(method, "/api/chat/", body=b"{}" if method == "POST" else None)
            reply = link.getresponse()
            text = reply.read()
            assert reply.status == 404 and b"not served from this Space" in text and b"cs-hug-documind" in text
            link.close()
    finally:
        server.shutdown()
    status = run.status_server([], {"documind"})
    threading.Thread(target=status.serve_forever, daemon=True).start()
    try:
        link = http.client.HTTPConnection("127.0.0.1", run.STATUS_PORT, timeout=5)
        link.request("GET", "/_space/status")
        body = __import__("json").loads(link.getresponse().read())
        assert body["programs"] == {"documind": {"state": "off"}} and "landlock" in body
    finally:
        status.shutdown()
        status.server_close()
