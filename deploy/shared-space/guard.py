"""
Start a Python module so that other programs in this container can't read its keys.

    python guard.py uvicorn main:app --port 8001        (like python -m uvicorn ...)

Everything in a Space runs as one user, and Linux lets a user read the environment of all their processes through
/proc. PR_SET_DUMPABLE=0 closes that. It is lost when a process starts another program, so it is set here, inside the
process that goes on to be the server. Files on disk stay readable: this is not a wall between the programs.
"""

from __future__ import annotations

import ctypes
import os
import runpy
import sys

PR_SET_DUMPABLE = 4


def close_proc() -> bool:
    """True when this process's /proc entries are now closed to other processes of the same user."""
    if not sys.platform.startswith("linux"):
        return False
    return ctypes.CDLL(None, use_errno=True).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) == 0


def go_first() -> None:
    """A program that runs at lower priority is also the first to go if the machine runs out of memory."""
    if sys.platform.startswith("linux") and os.nice(0) > 0:
        try:
            with open("/proc/self/oom_score_adj", "w") as f:
                f.write("500")
        except OSError as e:
            print(f"guard: memory priority not set ({e})", file=sys.stderr, flush=True)


if __name__ == "__main__":
    go_first()                         # before /proc is closed: afterwards this file can't be written either
    if not close_proc():
        print("guard: /proc could not be closed", file=sys.stderr, flush=True)
    sys.argv = sys.argv[1:]
    sys.path[0] = os.getcwd()          # as python -m does; it was this file's folder
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
