#!/usr/bin/env python3
"""Publish sanitized, compressed GB-1 baseline snapshots from local results.

Usage:
    .venv\\Scripts\\python.exe scripts\\publish_benchmark_data.py
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKENDS = ("embree", "optix", "cuda", "vulkan")
TOP_LEVEL_FIELDS = (
    "schema_version",
    "benchmark",
    "started_at",
    "finished_at",
    "git",
    "config",
    "precision",
    "timing_method",
    "backend_capabilities",
    "gpu_state_start",
    "gpu_state_end",
    "summary",
    "results",
)


def _select(source: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: source[key] for key in keys if key in source}


def _public_environment(env: dict[str, Any]) -> dict[str, Any]:
    host = env.get("host", {})
    toolchain = env.get("toolchain", {})
    gpu = env.get("gpu", {})
    probes = env.get("probes", {})
    power = host.get("power", {})
    msvc = toolchain.get("msvc", {})

    public = {
        "host": _select(
            host,
            ("os", "kernel", "edition", "cpu", "logical_cpus", "mem_total_gib"),
        ),
        "python": _select(env.get("python", {}), ("version",)),
        "toolchain": {
            "msvc": _select(msvc, ("display_name", "product_display_version", "vc_tools_version")),
            **_select(
                toolchain,
                (
                    "cl",
                    "windows_sdk",
                    "cmake",
                    "ninja",
                    "cuda_toolkit_version",
                    "nvcc_release",
                ),
            ),
        },
        "gpu": {
            "gpus": [
                _select(
                    device,
                    ("name", "driver_version", "memory_total", "compute_cap", "sm_count"),
                )
                for device in gpu.get("gpus", [])
            ]
        },
        "power_source": power.get("source"),
        "sdk_versions": {},
    }

    embree = probes.get("embree", {})
    optix = probes.get("optix", {})
    vulkan = probes.get("vulkan", {})
    if "embree.version" in embree:
        public["sdk_versions"]["embree"] = embree["embree.version"]
    public["sdk_versions"].update(
        _select(optix, ("optix.header_version", "optix.abi_version", "optix.rtcore_version"))
    )
    public["sdk_versions"].update(_select(vulkan, ("nvidia_device", "nvidia_rt_extensions_ok")))
    return public


def _public_gpu_state(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "timestamp": state.get("timestamp"),
        "gpus": [
            _select(
                device,
                (
                    "name",
                    "driver_version",
                    "clocks_sm",
                    "clocks_mem",
                    "temperature_gpu",
                    "power_draw",
                    "pstate",
                ),
            )
            for device in state.get("gpus", [])
        ],
    }


def _sanitize(raw: dict[str, Any], source_sha256: str) -> dict[str, Any]:
    public = {key: raw[key] for key in TOP_LEVEL_FIELDS if key in raw}
    public["environment"] = _public_environment(raw.get("environment", {}))
    for key in ("gpu_state_start", "gpu_state_end"):
        if key in raw:
            public[key] = _public_gpu_state(raw[key])
    public["source_artifact"] = {
        "filename": f"gb1_{raw['backend_capabilities']['backend_name']}_baseline.json",
        "sha256": source_sha256,
        "sanitized": True,
        "redactions": [
            "machine-local executable and SDK paths",
            "full device-probe output",
            "user-specific power-plan and battery details",
        ],
    }
    return public


def _write_gzip(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw_file:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=raw_file, mtime=0, compresslevel=9
        ) as out:
            out.write(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "benchmarks")
    args = parser.parse_args()

    for backend in BACKENDS:
        source = args.input_dir / f"gb1_{backend}_baseline.json"
        if not source.is_file():
            parser.error(f"missing baseline input: {source}")
        raw_bytes = source.read_bytes()
        raw = json.loads(raw_bytes)
        public = _sanitize(raw, hashlib.sha256(raw_bytes).hexdigest())
        output = args.output_dir / f"gb1_{backend}_baseline.json.gz"
        payload = json.dumps(public, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        _write_gzip(output, payload.encode("utf-8"))
        print(
            f"{backend}: {len(raw['results'])} records -> {output} "
            f"({output.stat().st_size:,} bytes; dirty={raw.get('git', {}).get('dirty')})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
