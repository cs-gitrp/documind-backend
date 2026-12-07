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
