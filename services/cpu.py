"""
How many CPU cores this process may actually use.

Inside containers os.cpu_count() reports the *host's* cores, while the cgroup quota
may allow only a few. ONNX Runtime and FAISS size their thread pools from the host
count, so dozens of threads fight over a couple of cores and inference slows down
several-fold. Size thread pools from this instead (override with CPU_THREADS).
"""

from __future__ import annotations

import math
import os


def _cgroup_quota() -> int | None:
    """CPU limit from cgroup v2 (cpu.max) or v1 (cfs_quota/period), rounded up; None if unlimited."""
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()[:2]
        if quota != "max":
            return max(1, math.ceil(int(quota) / int(period)))
        return None
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
            quota = int(f.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            period = int(f.read())
        return max(1, math.ceil(quota / period)) if quota > 0 else None
    except (OSError, ValueError):
        return None


def cpu_info() -> dict:
    count = os.cpu_count() or 1
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:  # Windows / macOS
        affinity = None
    return {"cpu_count": count, "affinity": affinity, "cgroup_quota": _cgroup_quota()}


def cpu_budget() -> int:
    if os.getenv("CPU_THREADS"):
        return max(1, int(os.environ["CPU_THREADS"]))
    info = cpu_info()
    candidates = [v for v in (info["cpu_count"], info["affinity"], info["cgroup_quota"]) if v]
    return max(1, min(candidates))
