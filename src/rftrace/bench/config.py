"""TOML benchmark configuration loader (ADR-012, stdlib ``tomllib``)."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rftrace.scene.synthetic import GENERATORS

VALID_RAY_TYPES = ("coherent", "point_source", "incoherent")
VALID_QUERIES = ("closest", "any")


@dataclass(frozen=True)
class WorkloadGroup:
    """One named Cartesian block of GB-1 workloads."""

    name: str
    scene_types: tuple[str, ...]
    triangle_counts: tuple[int, ...]
    ray_types: tuple[str, ...]
    ray_counts: tuple[int, ...]
    queries: tuple[str, ...]
    packet_sizes: tuple[int, ...] = (1,)
    coherent_hints: tuple[bool | None, ...] = (None,)
    check_accuracy: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GB1Config:
    """Parsed GB-1 benchmark configuration (all budgets in bytes, times in seconds)."""

    benchmark: str
    description: str
    backend: str
    backend_options: dict[str, object]
    scene_seed: int
    ray_seed: int
    warmup_runs: int
    measured_runs: int
    ray_budget_bytes: int
    max_host_memory_bytes: int
    accuracy_max_triangles: int
    accuracy_max_rays: int
    capture_probes: bool
    groups: tuple[WorkloadGroup, ...]
    source_path: str = ""
    raw: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d.pop("raw", None)
        return d


def load_gb1_config(path: str | Path) -> GB1Config:
    """Load and validate a GB-1 TOML configuration file."""
    cfg_path = Path(path)
    raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))

    run = raw.get("run", {})
    mem = raw.get("memory", {})
    acc = raw.get("accuracy", {})
    backend_sec = raw.get("backend", {})

    warmup = int(run.get("warmup_runs", 3))
    measured = int(run.get("measured_runs", 10))
    if warmup < 0 or measured < 1:
        raise ValueError("warmup_runs must be >= 0 and measured_runs >= 1")

    ray_budget = int(mem.get("ray_budget_bytes", 1024**3))
    max_host = int(mem.get("max_host_memory_bytes", 8 * 1024**3))
    if ray_budget <= 0 or max_host <= 0:
        raise ValueError("memory budgets must be positive")

    raw_groups = raw.get("groups", [])
    if not raw_groups:
        raise ValueError("GB-1 config must define at least one [[groups]] table")

    groups: list[WorkloadGroup] = []
    for g in raw_groups:
        scenes = tuple(g["scene_types"])
        rays = tuple(g["ray_types"])
        queries = tuple(g["queries"])
        tris = tuple(int(x) for x in g["triangle_counts"])
        rcounts = tuple(int(x) for x in g["ray_counts"])
        pkts = tuple(int(x) for x in g.get("packet_sizes", [1]))
        coh_raw = g.get("coherent_hints", ["auto"])
        coh: list[bool | None] = []
        for item in coh_raw:
            if item == "auto" or item is None:
                coh.append(None)
            elif isinstance(item, bool):
                coh.append(item)
            else:
                raise ValueError(f"coherent_hints entries must be bool or 'auto', got {item!r}")

        for s in scenes:
            if s not in GENERATORS:
                raise ValueError(f"unknown scene_type {s!r}")
        for r in rays:
            if r not in VALID_RAY_TYPES:
                raise ValueError(f"unknown ray_type {r!r}")
        for q in queries:
            if q not in VALID_QUERIES:
                raise ValueError(f"unknown query {q!r}")
        if any(n < 1 for n in tris) or any(r < 1 for r in rcounts):
            raise ValueError("triangle_counts and ray_counts must be >= 1")

        groups.append(
            WorkloadGroup(
                name=str(g["name"]),
                scene_types=scenes,
                triangle_counts=tris,
                ray_types=rays,
                ray_counts=rcounts,
                queries=queries,
                packet_sizes=pkts,
                coherent_hints=tuple(coh),
                check_accuracy=bool(g.get("check_accuracy", False)),
            )
        )

    backend_opts = dict(backend_sec.get("options", {}))
    return GB1Config(
        benchmark=str(raw.get("benchmark", "GB-1")),
        description=str(raw.get("description", "")),
        backend=str(backend_sec.get("name", "embree")),
        backend_options=backend_opts,
        scene_seed=int(run.get("scene_seed", 42)),
        ray_seed=int(run.get("ray_seed", 100)),
        warmup_runs=warmup,
        measured_runs=measured,
        ray_budget_bytes=ray_budget,
        max_host_memory_bytes=max_host,
        accuracy_max_triangles=int(acc.get("max_triangles", 10_000)),
        accuracy_max_rays=int(acc.get("max_rays", 100_000)),
        capture_probes=bool(run.get("capture_probes", False)),
        groups=tuple(groups),
        source_path=str(cfg_path),
        raw=raw,
    )
