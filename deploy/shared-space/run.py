"""
Runs the programs that share one Space (programs.toml) and keeps them apart.

* each program gets its own keys and a short list of ordinary variables, never another program's;
* a program that stops, hangs or grows past its memory limit is started again; the others carry on;
* GET /_space/status says how each one is doing: memory, restarts, last reason. No keys, no content;
* a program named in the Space variable SPACE_OFF (say "documind") isn't started: its port answers at once that it is
  served elsewhere, so the router never waits for it.

Standard library only: it must start whatever the programs' packages look like.
"""

from __future__ import annotations

import ctypes
import http.client
import json
import os
import signal
import subprocess
import sys
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATUS_PORT = 8000
ORDINARY = ("PATH", "HOME", "LANG", "LC_ALL", "TZ")
CHECK_SECONDS = 5
HEALTH_SECONDS = 15
HEALTH_TIMEOUT = 20
HEALTH_MISSES = 6            # about two minutes without an answer: hung, not just busy
MEMORY_MISSES = 2            # above the limit at two checks in a row, so a short peak is forgiven
STOP_SECONDS = 25            # DocuMind saves its last changes when it stops
STEADY_SECONDS = 300         # after this long a program counts as well again, and the wait before a restart starts over
STARTED = time.time()


def environment(spec: dict, space: dict[str, str]) -> dict[str, str]:
    """The variables one program may see, out of everything the Space was given."""
    env = {k: space[k] for k in ORDINARY if k in space}
    env["PYTHONUNBUFFERED"] = "1"
    env.update(spec.get("env", {}))
    own, passed = spec.get("secrets"), spec.get("pass")
    for name, value in space.items():
        if own and name.startswith(own):
            env[name[len(own):]] = value
        elif passed and name.startswith(passed):
            env[name] = value
    return env


def resident_mb(session: int, proc: Path = Path("/proc")) -> float:
    """Resident memory of every process in a session: the program and the children it started."""
    pages = 0
    for stat in proc.glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):          # it ended while we looked
            continue
        if int(fields[3]) == session:
            pages += int(fields[21])
    return pages * os.sysconf("SC_PAGE_SIZE") / 1e6 if pages else 0.0


def answers(port: int, path: str) -> bool:
    link = http.client.HTTPConnection("127.0.0.1", port, timeout=HEALTH_TIMEOUT)
    try:
        link.request("GET", path)
        return link.getresponse().status == 200
    except OSError:
        return False
    except http.client.HTTPException:
        return False
    finally:
        link.close()


class Program(threading.Thread):
    def __init__(self, name: str, spec: dict, stop: threading.Event) -> None:
        super().__init__(name=name, daemon=True)
        self.spec, self.stop = spec, stop
        self.process: subprocess.Popen | None = None
        self.state, self.restarts, self.last_reason = "starting", 0, None
        self.memory, self.peak, self.since = 0.0, 0.0, time.time()
        self.ready_after: float | None = None

    def say(self, text: str) -> None:
        print(f"[space] {self.name}: {text}", flush=True)

    def launch(self) -> None:
        nice = int(self.spec.get("nice", 0))
        self.process = subprocess.Popen(self.spec["command"], cwd=self.spec["cwd"], env=environment(self.spec, dict(os.environ)),
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                                        preexec_fn=(lambda: os.nice(nice)) if nice else None)
        self.state, self.since, self.ready_after = "starting", time.time(), None
        threading.Thread(target=self._print, args=(self.process,), daemon=True).start()

    def _print(self, process: subprocess.Popen) -> None:
        for line in process.stdout:                                   # type: ignore[union-attr]
            sys.stdout.write(f"[{self.name}] {line.decode('utf-8', 'replace')}")
            sys.stdout.flush()

    def end(self) -> None:
        """Stop the program and everything it started: politely, then for good."""
        p = self.process
        if p is None:
            return
        if p.poll() is None:
            p.terminate()                          # only the program itself: it winds up its own children
            try:
                p.wait(STOP_SECONDS)
            except subprocess.TimeoutExpired:
                pass
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        p.wait()

    def watch(self) -> str:
        """Returns why the program has to be started again."""
        p, port, path = self.process, self.spec.get("port"), self.spec.get("health")
        limit = float(self.spec["memory_mb"])
        over = missed = 0
        if not path:
            self.state = "running"
        next_health = 0.0
        while not self.stop.wait(1 if self.state == "starting" else CHECK_SECONDS):
            if p.poll() is not None:                                  # type: ignore[union-attr]
                return f"it stopped by itself (exit code {p.returncode})"          # type: ignore[union-attr]
            self.memory = resident_mb(p.pid)                          # type: ignore[union-attr]
            self.peak = max(self.peak, self.memory)
            over = over + 1 if self.memory > limit else 0
            if over >= MEMORY_MISSES:
                return f"it used {self.memory:.0f} MB, its limit is {limit:.0f} MB"
            if path and time.time() >= next_health:
                if answers(port, path):
                    if self.state == "starting":
                        self.ready_after = round(time.time() - self.since, 1)
                        self.say(f"ready after {self.ready_after} s")
                    self.state, missed = "running", 0
                elif self.state != "starting":
                    missed += 1
                    if missed >= HEALTH_MISSES:
                        return "it stopped answering"
                next_health = time.time() + (0 if self.state == "starting" else HEALTH_SECONDS)
        return "the Space is stopping"

    def run(self) -> None:
        wait = 1
        while not self.stop.is_set():
            try:
                self.launch()
                reason = self.watch()
            except Exception as e:  # noqa: BLE001 - one program's trouble must never end the others
                reason = f"it could not be started or watched ({type(e).__name__}: {e})"
            lasted = time.time() - self.since
            self.state = "stopping"
            self.end()
            if self.stop.is_set():
                break
            self.restarts += 1
            self.last_reason = reason
            wait = 1 if lasted > STEADY_SECONDS else min(wait * 2, 60)
            self.state = "waiting"
            self.say(f"{reason}; starting it again in {wait} s")
            self.stop.wait(wait)
        self.state = "stopped"

    def report(self) -> dict:
        return {"state": self.state, "up_s": round(time.time() - self.since), "ready_after_s": self.ready_after,
                "memory_mb": round(self.memory), "peak_mb": round(self.peak), "limit_mb": self.spec["memory_mb"],
                "restarts": self.restarts, "last_reason": self.last_reason}


def machine() -> dict:
    out: dict = {"cpus_seen": os.cpu_count()}
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        out["cpus_allowed"] = None if quota == "max" else round(int(quota) / int(period), 2)
    except (OSError, ValueError):
        pass
    for key, file in (("memory_limit_mb", "memory.max"), ("memory_mb", "memory.current")):
        try:
            text = Path("/sys/fs/cgroup", file).read_text().strip()
            out[key] = None if text == "max" else round(int(text) / 1e6)
        except (OSError, ValueError):
            pass
    return out


def landlock() -> int | str:
    """The Landlock version this kernel offers: with it a program can shut itself out of other programs' folders,
    without root. A word when there is none."""
    if not sys.platform.startswith("linux"):
        return "not Linux"
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    version = libc.syscall(ctypes.c_long(444), ctypes.c_void_p(None), ctypes.c_size_t(0), ctypes.c_uint32(1))
    return int(version) if version > 0 else f"unavailable ({os.strerror(ctypes.get_errno())})"


def switched_off(space: dict[str, str]) -> set[str]:
    return {name.strip() for name in space.get("SPACE_OFF", "").split(",") if name.strip()}


def stand_in(name: str, spec: dict) -> ThreadingHTTPServer:
    """Answers on a switched-off program's port: 404, and where it is served instead."""
    text = f"{name} is not served from this Space." + (f" It is at {spec['elsewhere']}" if spec.get("elsewhere") else "")
    body = (text + "\n").encode()

    class Elsewhere(BaseHTTPRequestHandler):
        def answer(self) -> None:
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = answer

        def log_message(self, *_args) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", spec["port"]), Elsewhere)


def status_server(programs: list[Program], off: set[str] = frozenset()) -> ThreadingHTTPServer:
    built = HERE / "built.json"
    commits = json.loads(built.read_text()) if built.exists() else {}

    class Status(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?")[0] != "/_space/status":
                self.send_error(404)
                return
            seen = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
            body = json.dumps({"up_s": round(time.time() - STARTED), "commits": commits, "machine": machine(),
                               "landlock": landlock(),
                               "your_address": seen,          # to check that the router passes visitors' addresses on
                               "programs": {p.name: p.report() for p in programs} | {n: {"state": "off"} for n in sorted(off)}},
                              indent=1).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", STATUS_PORT), Status)


def main(config: Path = HERE / "programs.toml") -> None:
    from guard import close_proc

    close_proc()                    # this process holds every program's keys
    stop = threading.Event()
    specs = tomllib.loads(config.read_text(encoding="utf-8"))
    off = switched_off(dict(os.environ)) & set(specs)
    programs = [Program(name, spec, stop) for name, spec in specs.items() if name not in off]
    for name in off:
        if specs[name].get("port"):
            threading.Thread(target=stand_in(name, specs[name]).serve_forever, daemon=True).start()
        print(f"[space] {name}: switched off (SPACE_OFF)", flush=True)
    server = status_server(programs, off)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for p in programs:
        p.start()
    while not stop.wait(1):
        pass
    for p in programs:
        p.join(STOP_SECONDS + 5)


if __name__ == "__main__":
    main()
