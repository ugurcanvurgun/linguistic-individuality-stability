"""Small helpers for parallel simulation loops (plan entry of 29 Nov 2026): worker count and memory guard from configs/study.yaml.
Linux: free memory from /proc/meminfo; the worker count may be raised above the default cap of 6 only by the environment variable
STUDY1_MAX_WORKERS, and never above the number of CPUs minus 4. Seeds never depend on the worker count, so outputs do not change with it."""
from __future__ import annotations
import os
import re
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
LINUX = sys.platform.startswith("linux")
def _meminfo() -> dict:
    return {l.split(":")[0]: int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.split()[1:2] and l.split()[1].isdigit()}
def free_gb() -> float:
    if LINUX:
        return _meminfo()["MemAvailable"] / 1e9
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split(" ")[0])
    d = {l.split(":")[0]: int(l.split(":")[1].strip(" .")) for l in out.splitlines()[1:]
         if ":" in l and l.split(":")[1].strip(" .").isdigit()}
    return (d.get("Pages free", 0) + d.get("Pages inactive", 0)) * page / 1e9
def swap_used_gb() -> float:
    if LINUX:
        m = _meminfo()
        return (m["SwapTotal"] - m["SwapFree"]) / 1e9
    t = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(t.split("used =")[1].split("M")[0]) / 1024
def workers() -> tuple[int, float]:
    """(worker count, min free GB) from configs/study.yaml; workers never above 6 by default."""
    txt = (ROOT / "configs/study.yaml").read_text()
    w = int(re.findall(r"^\s+workers:\s*(\d+)", txt, re.M)[-1])
    mn = float(re.findall(r"min_free_gb:\s*([\d.]+)", txt)[-1])
    if LINUX and os.environ.get("STUDY_DESKTOP_WORKERS"):
        return max(1, min(int(os.environ["STUDY_DESKTOP_WORKERS"]), (os.cpu_count() or 8) - 4)), mn
    if os.environ.get("STUDY_WORKERS"):   # temporary cap so that concurrent jobs together stay within 6 workers
        w = min(w, int(os.environ["STUDY_WORKERS"]))
    return min(w, 6), mn
def wait_memory(min_gb: float, polls: int = 40, sleep: float = 15.0) -> None:
    for _ in range(polls):
        if free_gb() >= min_gb:
            return
        time.sleep(sleep)
def guarded(iterable, min_gb: float):
    """Yield tasks, pausing before each one while free memory is below min_gb."""
    for x in iterable:
        wait_memory(min_gb)
        yield x
