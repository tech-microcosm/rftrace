#!/usr/bin/env python3
"""Run commands inside a Visual Studio 2022 x64 developer environment without touching PATH.

Standard library only. Locates Visual Studio with ``vswhere.exe``, runs ``vcvars64.bat`` in a
child ``cmd.exe``, captures the resulting environment, and passes it to child processes only.
The global/system environment and shell profiles are never modified.

The instance that has both the MSVC x64 tools and the bundled CMake/Ninja component is
preferred (VS Build Tools on the reference machine).

Usage:
    python scripts/vsdev.py cl                      # any command, run in the dev environment
    python scripts/vsdev.py cmake --version
    python scripts/vsdev.py --info                  # print the selected instance as JSON
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

VSWHERE = (
    Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    / "Microsoft Visual Studio"
    / "Installer"
    / "vswhere.exe"
)
VC_TOOLS = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
VC_CMAKE = "Microsoft.VisualStudio.Component.VC.CMake.Project"


def _vswhere(*requires: str) -> list[dict]:
    if not VSWHERE.is_file():
        return []
    cmd = [str(VSWHERE), "-products", "*", "-format", "json", "-utf8"]
    for component in requires:
        cmd += ["-requires", component]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    return json.loads(out.stdout or "[]") if out.returncode == 0 else []


@functools.cache
def find_instance() -> dict | None:
    """Newest VS instance with x64 MSVC tools, preferring one that also bundles CMake/Ninja."""
    for candidates in (_vswhere(VC_TOOLS, VC_CMAKE), _vswhere(VC_TOOLS)):
        if candidates:
            inst = max(
                candidates, key=lambda i: tuple(map(int, i["installationVersion"].split(".")))
            )
            root = Path(inst["installationPath"])
            ver_file = root / "VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt"
            return {
                "display_name": inst.get("displayName"),
                "installation_path": str(root),
                "installation_version": inst["installationVersion"],
                "product_display_version": inst.get("catalog", {}).get("productDisplayVersion"),
                "vc_tools_version": ver_file.read_text().strip() if ver_file.is_file() else None,
                "vcvars64": str(root / "VC/Auxiliary/Build/vcvars64.bat"),
            }
    return None


@functools.cache
def _dev_env_cached() -> tuple[tuple[str, str], ...]:
    inst = find_instance()
    if inst is None:
        raise RuntimeError("no Visual Studio instance with MSVC x64 tools found (vswhere)")
    # `cmd /s /c ""<bat>" && set"`: /s strips the outer quotes and keeps the inner ones.
    cmdline = f'cmd.exe /d /s /c ""{inst["vcvars64"]}" >nul && set"'
    out = subprocess.run(cmdline, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"vcvars64.bat failed: {out.stderr.strip() or out.stdout.strip()}")
    env = {}
    for line in out.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep and key:
            env[key] = value
    return tuple(env.items())


def _machine_cuda_path() -> str | None:
    if sys.platform != "win32":
        return None
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ) as k:
            val = str(winreg.QueryValueEx(k, "CUDA_PATH")[0])
            return val if Path(val).is_dir() else None
    except OSError:
        return None


def dev_env(extra_path: list[str] | None = None) -> dict[str, str]:
    """Environment dict for child processes (copy); optionally prepend directories to PATH."""
    env = dict(_dev_env_cached())
    cuda_root = env.get("CUDA_PATH") or _machine_cuda_path()
    paths = list(extra_path or [])
    if cuda_root and Path(cuda_root).is_dir():
        env["CUDA_PATH"] = cuda_root
        # The CUDA MSBuild integration (VS generator) reads CUDA_PATH_V<major>_<minor>.
        env["CUDA_PATH_V13_1"] = cuda_root
        cuda_bin = str(Path(cuda_root) / "bin")
        if cuda_bin not in env.get("Path", ""):
            paths.append(cuda_bin)
    if paths:
        env["Path"] = os.pathsep.join([*paths, env.get("Path", env.get("PATH", ""))])
        env.pop("PATH", None)
    return env


def which(program: str, env: dict[str, str] | None = None) -> str | None:
    """Resolve ``program`` against the dev-environment PATH (CreateProcess uses the parent's)."""
    env = env or dev_env()
    return shutil.which(program, path=env.get("Path") or env.get("PATH"))


def run(cmd: list[str], env: dict[str, str] | None = None, **kwargs) -> subprocess.CompletedProcess:
    """subprocess.run in the dev environment, resolving the executable on its PATH."""
    env = env or dev_env()
    exe = which(cmd[0], env) or cmd[0]
    return subprocess.run([exe, *cmd[1:]], env=env, check=False, **kwargs)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    if sys.argv[1] == "--info":
        print(json.dumps(find_instance(), indent=2))
        return 0
    return run(sys.argv[1:]).returncode


if __name__ == "__main__":
    sys.exit(main())
