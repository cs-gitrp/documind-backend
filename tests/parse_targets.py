"""Tiny targets for tests/test_safe_parse.py, run in the parser's child process. Kept import-free so the child
starts small, like the real parser (services/parsers.py)."""
import os
import time


def sleepy(seconds):
    time.sleep(seconds)


def crashes():
    os._exit(3)


def allocate(mb):
    return len(bytearray(mb * 1024 * 1024))


def environment(*names):
    return [os.environ.get(n) for n in names]


def counts(n, progress=None):
    for i in range(n):
        if progress:
            progress(f"step {i + 1} of {n}")
    return n


def counts_slowly(n, progress=None):
    for i in range(n):
        if progress:
            progress(f"step {i + 1}")
        time.sleep(1)
    return n
