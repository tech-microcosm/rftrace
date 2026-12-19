#!/usr/bin/env python3
"""Capture a reproducible snapshot of the RFTrace development environment (native Windows).

Standard library only, so it runs before any project dependency is installed. It never
modifies the system: registry access is read-only, and probes are compiled into a temporary
directory inside a Visual Studio developer environment that exists only for child processes
(``scripts/vsdev.py``).

Usage:
    python scripts/check_env.py                 # summary to stdout
    python scripts/check_env.py --probes        # also build/run CUDA, Vulkan, OptiX, Embree probes
    python scripts/check_env.py --json out.json # machine-readable record (for benchmark metadata)
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.platform != "win32":
    sys.exit("check_env.py targets native Windows (ADR-005); Linux/WSL support is retired.")

import winreg  # noqa: E402  (Windows-only stdlib module)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vsdev  # noqa: E402

SCHEMA_VERSION = 2  # 1 = retired Linux/WSL record; 2 = Windows record (same top-level keys)
ROOT = Path(__file__).resolve().parent.parent
PROBE_DIR = ROOT / "scripts" / "probes"
MANIFEST = ROOT / "third_party" / "manifest.json"
DOWNLOADS = ROOT / "third_party" / "downloads"
SYSTEM32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
VK_RT_EXTENSIONS = (
    "VK_KHR_acceleration_structure",
    "VK_KHR_ray_query",
    "VK_KHR_ray_tracing_pipeline",
)


def run(cmd: list[str], timeout: float = 60.0, env: dict | None = None) -> str | None:
    """Run a command and return stripped stdout, or None if unavailable/failed."""
    exe = shutil.which(cmd[0], path=(env or os.environ).get("Path")) or cmd[0]
    if not Path(exe).is_file():
        return None
    try:
        out = subprocess.run(
            [exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout, check=False, env=env
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def first_line(text: str | None) -> str | None:
    return text.splitlines()[0] if text else None


def parse_kv(text: str | None) -> dict[str, str]:
    """Parse `key=value` lines emitted by the probes."""
    result: dict[str, str] = {}
    for line in (text or "").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            result[key] = f"{result[key]}; {value}" if key in result else value
    return result


def reg_value(root: int, key: str, name: str) -> object | None:
    try:
        with winreg.OpenKey(root, key) as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def machine_env(name: str) -> str | None:
    """Machine-level environment variable (catches installs made after this process started)."""
    key = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
    value = reg_value(winreg.HKEY_LOCAL_MACHINE, key, name)
    return str(value) if value else None


# ----------------------------------------------------------------------------------- host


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


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def power_info() -> dict[str, object]:
    status = _SystemPowerStatus()
    source = None
    battery = None
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        source = {0: "battery", 1: "ac"}.get(status.ACLineStatus, "unknown")
        battery = None if status.BatteryLifePercent == 255 else status.BatteryLifePercent
    scheme = run([str(SYSTEM32 / "powercfg.exe"), "/getactivescheme"])
    match = re.search(r"\((.+)\)\s*$", scheme or "")
    return {
        "source": source,
        "battery_percent": battery,
        "power_plan": match.group(1) if match else None,
    }


def host_info() -> dict[str, object]:
    cv = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion"
    hklm = winreg.HKEY_LOCAL_MACHINE
    build = reg_value(hklm, cv, "CurrentBuild")
    ubr = reg_value(hklm, cv, "UBR")
    cpu = reg_value(hklm, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString")
    mem = _MemoryStatusEx()
    mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    gfx = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
    hags = reg_value(hklm, gfx, "HwSchMode")
    tdr = reg_value(hklm, gfx, "TdrDelay")
    return {
        "os": f"Windows {platform.release()} ({reg_value(hklm, cv, 'DisplayVersion')})",
        "kernel": f"10.0.{build}.{ubr}" if build else platform.version(),
        "is_wsl": False,
        "edition": reg_value(hklm, cv, "EditionID"),
        "cpu": str(cpu).strip() if cpu else platform.processor(),
        "logical_cpus": os.cpu_count(),
        "mem_total_gib": round(mem.ullTotalPhys / 1024**3, 1),
        "power": power_info(),
        "hw_gpu_scheduling": {2: "on", 1: "off"}.get(hags, "not set (OS default)"),
        "tdr_delay_s": tdr if tdr is not None else "default (2)",
        "long_paths_enabled": bool(
            reg_value(hklm, r"SYSTEM\CurrentControlSet\Control\FileSystem", "LongPathsEnabled")
        ),
    }


def python_info() -> dict[str, object]:
    in_venv = sys.prefix != sys.base_prefix
    return {
        "version": platform.python_version(),
        "executable": sys.executable,
        "in_venv": in_venv,
        "venv": sys.prefix if in_venv else None,
    }


# ------------------------------------------------------------------------------ toolchain


def cuda_path() -> tuple[Path | None, str | None]:
    """CUDA toolkit root from CUDA_PATH (process env first, then machine env), and the source."""
    for source, value in (
        ("process", os.environ.get("CUDA_PATH")),
        ("machine", machine_env("CUDA_PATH")),
    ):
        if value and Path(value).is_dir():
            return Path(value), source
    return None, None


def toolchain_info(env: dict[str, str] | None) -> dict[str, object]:
    inst = vsdev.find_instance()
    cl_banner = None
    if env is not None:
        cl = vsdev.which("cl", env)
        if cl:
            out = subprocess.run([cl], capture_output=True, text=True, env=env, check=False)
            cl_banner = first_line(out.stderr.strip())
    cmake_exe = vsdev.which("cmake", env) if env else shutil.which("cmake")
    ninja_exe = vsdev.which("ninja", env) if env else shutil.which("ninja")
    cuda_root, cuda_source = cuda_path()
    nvcc = cuda_root / "bin" / "nvcc.exe" if cuda_root else None
    nvcc_out = run([str(nvcc), "--version"]) if nvcc and nvcc.is_file() else None
    nvcc_rel = re.search(r"release ([\d.]+), V([\d.]+)", nvcc_out or "")
    version_json = cuda_root / "version.json" if cuda_root else None
    cuda_version = None
    if version_json and version_json.is_file():
        cuda_version = json.loads(version_json.read_text()).get("cuda", {}).get("version")
    return {
        "msvc": inst,
        "cl": cl_banner,
        "windows_sdk": env.get("WindowsSDKVersion", "").strip("\\") or None if env else None,
        "cmake": first_line(run([cmake_exe, "--version"])) if cmake_exe else None,
        "cmake_path": cmake_exe,
        "ninja": run([ninja_exe, "--version"]) if ninja_exe else None,
        "ninja_path": ninja_exe,
        "git": run(["git", "--version"]),
        "cuda_path": str(cuda_root) if cuda_root else None,
        "cuda_path_source": cuda_source,
        "cuda_toolkit_version": cuda_version,
        "nvcc": nvcc_out.splitlines()[-1] if nvcc_out else None,
        "nvcc_release": nvcc_rel.group(2) if nvcc_rel else None,
        "nvcc_path": str(nvcc) if nvcc and nvcc.is_file() else None,
        "nvcc_on_path": shutil.which("nvcc") is not None,
    }


# ------------------------------------------------------------------------------------ GPU

# JSON key -> nvidia-smi --query-gpu field
GPU_FIELDS = {
    "name": "name",
    "driver_version": "driver_version",
    "memory_total": "memory.total",
    "compute_cap": "compute_cap",
    "clocks_sm": "clocks.sm",
    "clocks_mem": "clocks.mem",
    "temperature_gpu": "temperature.gpu",
    "power_draw": "power.draw",
    "pstate": "pstate",
}


def gpu_info() -> dict[str, object]:
    query = run(
        [
            "nvidia-smi",
            "--query-gpu=" + ",".join(GPU_FIELDS.values()),
            "--format=csv,noheader",
        ]
    )
    gpus = [
        dict(zip(GPU_FIELDS, (s.strip() for s in line.split(",")), strict=False))
        for line in (query or "").splitlines()
    ]
    smi_header = run(["nvidia-smi"])
    match = re.search(r"CUDA Version:\s*([\d.]+)", smi_header or "")
    return {"gpus": gpus, "driver_max_cuda": match.group(1) if match else None}


def optix_info() -> dict[str, object]:
    """Locate the driver's nvoptix.dll (loaded at runtime by optix_stubs.h) and its entry point."""
    store = SYSTEM32 / "DriverStore" / "FileRepository"
    dlls = sorted(store.glob("*/nvoptix.dll"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not dlls:
        return {
            "nvoptix_dll": None,
            "usable": False,
            "note": "nvoptix.dll not found in DriverStore",
        }
    try:
        lib = ctypes.WinDLL(str(dlls[0]))
        has_entry = hasattr(lib, "optixQueryFunctionTable")
    except OSError as exc:
        return {"nvoptix_dll": str(dlls[0]), "usable": False, "note": str(exc)}
    return {
        "nvoptix_dll": str(dlls[0]),
        "nvoptix_dll_count": len(dlls),
        "optixQueryFunctionTable": has_entry,
        "usable": has_entry,
    }


def vulkan_icds() -> list[str]:
    """ICD manifests registered for the loader (Khronos key and display-adapter class keys)."""
    found: set[str] = set()
    for view in (winreg.KEY_WOW64_64KEY,):
        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Khronos\Vulkan\Drivers",
                0,
                winreg.KEY_READ | view,
            ) as k:
                for i in range(winreg.QueryInfoKey(k)[1]):
                    found.add(Path(winreg.EnumValue(k, i)[0]).name)
        except OSError:
            pass
    cls = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    for i in range(32):
        value = reg_value(winreg.HKEY_LOCAL_MACHINE, rf"{cls}\{i:04d}", "VulkanDriverName")
        for item in value if isinstance(value, list) else [value] if value else []:
            found.add(Path(str(item)).name)
    return sorted(found)


# --------------------------------------------------------------------------------- probes


def third_party_dir(name: str) -> Path | None:
    try:
        pkg = json.loads(MANIFEST.read_text(encoding="utf-8"))["packages"][name]
    except (OSError, KeyError, ValueError):
        return None
    tree = DOWNLOADS / pkg["extract_dir"]
    return tree if tree.is_dir() else None


def build_and_run(
    build: list[str],
    exe: Path,
    env: dict[str, str],
    cwd: Path,
    run_env: dict[str, str] | None = None,
) -> dict[str, object]:
    out = vsdev.run(build, env=env, cwd=cwd, capture_output=True, text=True, timeout=600)
    if out.returncode != 0 or not exe.is_file():
        tail = (out.stdout + out.stderr).strip().splitlines()[-8:]
        return {"error": "build failed", "log": tail}
    try:
        res = subprocess.run(
            [str(exe)], capture_output=True, text=True, timeout=120, check=False, env=run_env or env
        )
    except subprocess.TimeoutExpired:
        return {"error": "run timed out"}
    result: dict[str, object] = parse_kv(res.stdout)
    result["exit_code"] = res.returncode
    return result


def vulkaninfo_devices() -> list[str]:
    text = run([str(SYSTEM32 / "vulkaninfo.exe"), "--summary"])
    return re.findall(r"deviceName\s*=\s*(.+)", text or "")


def summarize_vulkan(result: dict[str, object]) -> None:
    """Flag the native NVIDIA device and whether it exposes the required KHR RT extensions.

    Devices named "Microsoft Direct3D12 (...)" are Mesa Dozen layers over D3D12, not the
    NVIDIA Vulkan ICD, and are ignored here.
    """
    count = int(str(result.get("vulkan.device_count", 0)) or 0)
    names = [str(result.get(f"vulkan.device[{i}].name")) for i in range(count)]
    for i, name in enumerate(names):
        native = not name.startswith("Microsoft Direct3D12")
        if str(result.get(f"vulkan.device[{i}].vendor")) == "0x10de" and native:
            exts = set(str(result.get(f"vulkan.device[{i}].ext", "")).split("; "))
            result["nvidia_device"] = name
            result["nvidia_rt_extensions_ok"] = all(e in exts for e in VK_RT_EXTENSIONS)
            break
    else:
        result["nvidia_device"] = None
        result["nvidia_rt_extensions_ok"] = False
    reference = vulkaninfo_devices()
    result["vulkaninfo_devices"] = reference
    result["matches_vulkaninfo"] = sorted(names) == sorted(reference) if reference else None


def run_probes(env: dict[str, str], gpu: dict[str, object]) -> dict[str, object]:
    results: dict[str, object] = {}
    cuda_root, _ = cuda_path()
    gpus = gpu.get("gpus") or [{}]
    cc = str(gpus[0].get("compute_cap", "")).replace(".", "")  # type: ignore[union-attr]
    arch = f"-arch=sm_{cc}" if cc.isdigit() else "-arch=native"
    with tempfile.TemporaryDirectory(prefix="rftrace_probe_") as tmp:
        tmpdir = Path(tmp)
        if cuda_root and (cuda_root / "bin" / "nvcc.exe").is_file():
            exe = tmpdir / "cuda_probe.exe"
            nvcc = str(cuda_root / "bin" / "nvcc.exe")
            results["cuda"] = build_and_run(
                [nvcc, arch, "-o", str(exe), str(PROBE_DIR / "cuda_probe.cu")], exe, env, tmpdir
            )
            results["cuda"]["nvcc_arch"] = arch  # type: ignore[index]
        else:
            results["cuda"] = {"skipped": "CUDA toolkit not found (CUDA_PATH)"}

        exe = tmpdir / "vk_probe.exe"
        vk = build_and_run(
            ["cl", "/nologo", "/O1", str(PROBE_DIR / "vk_probe.c")], exe, env, tmpdir
        )
        if "error" not in vk:
            summarize_vulkan(vk)
        results["vulkan"] = vk

        optix_dir = third_party_dir("optix")
        if not optix_dir:
            results["optix"] = {
                "skipped": "OptiX headers not fetched (scripts/fetch_third_party.py)"
            }
        elif not cuda_root:
            results["optix"] = {"skipped": "CUDA toolkit not found (needed for cuda.h / cudart)"}
        else:
            exe = tmpdir / "optix_probe.exe"
            results["optix"] = build_and_run(
                [
                    "cl", "/nologo", "/EHsc", "/O1",
                    f"/I{optix_dir / 'include'}", f"/I{cuda_root / 'include'}",
                    str(PROBE_DIR / "optix_probe.cpp"),
                    "/link", f"/LIBPATH:{cuda_root / 'lib' / 'x64'}",
                    "cudart.lib", "cfgmgr32.lib", "advapi32.lib",
                ],
                exe, env, tmpdir,
            )  # fmt: skip

        embree_dir = third_party_dir("embree")
        if not embree_dir:
            results["embree"] = {"skipped": "Embree not fetched (scripts/fetch_third_party.py)"}
        else:
            exe = tmpdir / "embree_probe.exe"
            run_env = dict(env)
            run_env["Path"] = os.pathsep.join([str(embree_dir / "bin"), env.get("Path", "")])
            results["embree"] = build_and_run(
                [
                    "cl", "/nologo", "/EHsc", "/O1", f"/I{embree_dir / 'include'}",
                    str(PROBE_DIR / "embree_probe.cpp"),
                    "/link", str(embree_dir / "lib" / "embree4.lib"),
                ],
                exe, env, tmpdir, run_env,
            )  # fmt: skip
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--probes", action="store_true", help="build and run CUDA/Vulkan/OptiX/Embree probes"
    )
    parser.add_argument("--json", type=Path, help="write the record to this JSON file")
    args = parser.parse_args()

    try:
        env: dict[str, str] | None = vsdev.dev_env()
        env_error = None
    except RuntimeError as exc:
        env, env_error = None, str(exc)

    gpu = gpu_info()
    record: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": host_info(),
        "python": python_info(),
        "toolchain": toolchain_info(env),
        "gpu": gpu,
        "optix": optix_info(),
        "vulkan_icds": vulkan_icds(),
    }
    if env_error:
        record["toolchain"]["error"] = env_error  # type: ignore[index]
    if args.probes:
        record["probes"] = run_probes(env, gpu) if env else {"error": env_error}

    text = json.dumps(record, indent=2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
