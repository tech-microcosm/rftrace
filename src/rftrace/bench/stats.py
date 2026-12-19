"""Timing summaries, host memory measurement, and benchmark provenance capture."""

from __future__ import annotations

import ctypes
import datetime as dt
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

#: GB-1 A3 CV threshold for workloads with R >= 1e6 (benchmarks/README.md).
GB1_A3_CV_THRESHOLD = 0.05
GB1_A3_MIN_RAYS = 1_000_000

GPU_SNAPSHOT_FIELDS = (
    "name",
    "driver_version",
    "clocks.sm",
    "clocks.mem",
    "temperature.gpu",
    "power.draw",
    "pstate",
)


@dataclass(frozen=True)
class TimingSummary:
    """Summary statistics over repeated timing measurements (seconds)."""

    samples: int
    median_s: float
    min_s: float
    max_s: float
    mean_s: float
    std_s: float
    p25_s: float
    p75_s: float
    iqr_s: float
    cv: float  # sample std / mean
    iqr_over_median: float  # robust dispersion: IQR / median

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def summarize_times(samples_s: Sequence[float]) -> TimingSummary:
    """Compute median, min, max, mean, sample std, IQR, and CV over ``samples_s``."""
    arr = np.asarray(samples_s, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("samples_s must be non-empty")
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    p25, med, p75 = (float(x) for x in np.percentile(arr, [25, 50, 75]))
    iqr = p75 - p25
    cv = std / mean if mean > 0 else 0.0
    iqr_over_med = iqr / med if med > 0 else 0.0
    return TimingSummary(
        samples=int(arr.size),
        median_s=med,
        min_s=float(np.min(arr)),
        max_s=float(np.max(arr)),
        mean_s=mean,
        std_s=std,
        p25_s=p25,
        p75_s=p75,
        iqr_s=iqr,
        cv=cv,
        iqr_over_median=iqr_over_med,
    )


# ---------------------------------------------------------------------------- host memory


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def host_memory_bytes() -> dict[str, int | None]:
    """Current RSS, peak RSS, and available physical RAM (bytes) on Windows."""
    if sys.platform != "win32":
        return {"rss_bytes": None, "peak_rss_bytes": None, "avail_phys_bytes": None}
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    pmc = _ProcessMemoryCounters()
    pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
    proc = kernel32.GetCurrentProcess()
    ok = bool(psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb))
    mem = _MemoryStatusEx()
    mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
    kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    return {
        "rss_bytes": int(pmc.WorkingSetSize) if ok else None,
        "peak_rss_bytes": int(pmc.PeakWorkingSetSize) if ok else None,
        "avail_phys_bytes": int(mem.ullAvailPhys),
    }


# ----------------------------------------------------------------------------- provenance


def find_repo_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for p in (here, *here.parents):
        if (p / "pyproject.toml").is_file() and (p / "scripts" / "check_env.py").is_file():
            return p
    return Path.cwd()


def git_provenance(repo_root: Path) -> dict[str, object]:
    """Current commit hash, branch, and working-tree dirty flag."""
    if shutil.which("git") is None:
        return {"commit": None, "branch": None, "dirty": None}

    def _git(*args: str) -> str | None:
        out = subprocess.run(
            ["git", *args], cwd=repo_root, capture_output=True, text=True, check=False
        )
        return out.stdout.strip() if out.returncode == 0 else None

    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def gpu_state_snapshot() -> dict[str, object]:
    """Lightweight GPU clocks/temperature/power/pstate snapshot for start/end metadata."""
    ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    if shutil.which("nvidia-smi") is None:
        return {"timestamp": ts, "gpus": []}
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=" + ",".join(GPU_SNAPSHOT_FIELDS),
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    gpus = []
    if out.returncode == 0:
        keys = [f.replace(".", "_") for f in GPU_SNAPSHOT_FIELDS]
        for line in out.stdout.strip().splitlines():
            gpus.append(dict(zip(keys, (s.strip() for s in line.split(",")), strict=False)))
    return {"timestamp": ts, "gpus": gpus}


def capture_environment(repo_root: Path, *, probes: bool = False) -> dict[str, object]:
    """Run ``scripts/check_env.py`` and return its parsed JSON environment snapshot."""
    script = repo_root / "scripts" / "check_env.py"
    if not script.is_file():
        return {"error": f"check_env.py not found at {script}"}
    cmd = [sys.executable, str(script)]
    if probes:
        cmd.append("--probes")
    out = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        return {"error": f"check_env.py exited {out.returncode}", "stderr": out.stderr.strip()}
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError as exc:
        return {"error": f"failed to parse check_env.py output: {exc}"}
