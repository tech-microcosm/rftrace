"""Embree 4 CPU ray-tracing backend (ADR-007, ADR-008, ADR-009)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from rftrace.backends.base import (
    ANY_BYTES_PER_RAY,
    CLOSEST_BYTES_PER_RAY,
    BackendCapabilities,
    BackendRayArrays,
    BuildStats,
    QueryStats,
    RayTracingBackend,
    batch_size_for_budget,
)
from rftrace.rays.batch import HitBatch, RayBatch
from rftrace.scene.scene import BackendGeometry, Scene

_DLL_HANDLES: list[object] = []
_EMBREE_MOD = None


def _find_embree_bin_dir() -> Path | None:
    env_dir = os.environ.get("RFTRACE_EMBREE_BIN")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    # Locate repo root from this file: src/rftrace/backends/embree.py -> parents[3]
    for parent in Path(__file__).resolve().parents:
        manifest = parent / "third_party" / "manifest.json"
        if manifest.is_file():
            try:
                pkg = json.loads(manifest.read_text(encoding="utf-8"))["packages"]["embree"]
                bin_dir = parent / "third_party" / "downloads" / pkg["extract_dir"] / "bin"
                if bin_dir.is_dir():
                    return bin_dir
            except (OSError, KeyError, ValueError):
                pass
            break
    return None


def _load_native():
    global _EMBREE_MOD
    if _EMBREE_MOD is not None:
        return _EMBREE_MOD
    if sys.platform == "win32":
        bin_dir = _find_embree_bin_dir()
        if bin_dir is not None and not _DLL_HANDLES:
            _DLL_HANDLES.append(os.add_dll_directory(str(bin_dir)))
    from rftrace import _embree

    _EMBREE_MOD = _embree
    return _EMBREE_MOD


class EmbreeBackend(RayTracingBackend):
    """Embree 4.4.1 CPU backend wrapping the native ``rftrace._embree`` extension.

    Geometry is traced in FP32 (two-sided, no back-face culling). By default ``robust=True``
    enables Embree's watertight ``RTC_SCENE_FLAG_ROBUST`` intersector.
    """

    def __init__(
        self,
        *,
        build_quality: str = "medium",
        robust: bool = True,
        compact: bool = False,
        num_threads: int = 0,
        packet_size: int = 1,
        coherent_hint: bool = False,
        max_memory_bytes: int = 0,
    ) -> None:
        mod = _load_native()
        cfg = mod.EmbreeConfig()
        cfg.build_quality = build_quality
        cfg.robust = robust
        cfg.compact = compact
        cfg.num_threads = num_threads
        cfg.packet_size = packet_size
        cfg.coherent_hint = coherent_hint
        cfg.max_memory_bytes = max_memory_bytes
        self._config = {
            "build_quality": build_quality,
            "robust": robust,
            "compact": compact,
            "num_threads": num_threads,
            "packet_size": packet_size,
            "coherent_hint": coherent_hint,
            "max_memory_bytes": max_memory_bytes,
        }
        self._session = mod.EmbreeSession(cfg)

    @property
    def config(self) -> dict[str, object]:
        return dict(self._config)

    @property
    def has_scene(self) -> bool:
        return bool(self._session.has_scene())

    def capabilities(self) -> BackendCapabilities:
        c = self._session.capabilities()
        return BackendCapabilities(
            backend_name=c.backend_name,
            backend_version=c.backend_version,
            device_type=c.device_type,
            precision=c.precision,
            two_sided=c.two_sided,
            watertight=c.watertight,
            supports_closest_hit=c.supports_closest_hit,
            supports_any_hit=c.supports_any_hit,
            supports_packet_rays=c.supports_packet_rays,
            supports_analytic_spheres=c.supports_analytic_spheres,
            max_threads=c.max_threads,
            detail=c.detail,
        )

    def build(self, scene: Scene | BackendGeometry) -> BuildStats:
        geom = scene.backend_arrays() if isinstance(scene, Scene) else scene
        s = self._session.build(geom.vertices, geom.indices, geom.geom_ids)
        return BuildStats(
            build_time_s=s.build_time_s,
            upload_time_s=s.upload_time_s,
            device_init_time_s=s.device_init_time_s,
            accel_bytes=s.accel_bytes,
            peak_build_bytes=s.peak_build_bytes,
            num_vertices=s.num_vertices,
            num_triangles=s.num_triangles,
            timing_method=s.timing_method,
        )

    def last_build_stats(self) -> BuildStats:
        s = self._session.last_build_stats()
        return BuildStats(
            build_time_s=s.build_time_s,
            upload_time_s=s.upload_time_s,
            device_init_time_s=s.device_init_time_s,
            accel_bytes=s.accel_bytes,
            peak_build_bytes=s.peak_build_bytes,
            num_vertices=s.num_vertices,
            num_triangles=s.num_triangles,
            timing_method=s.timing_method,
        )

    def clear(self) -> None:
        self._session.clear()

    def closest_hit_raw(
        self,
        rays: RayBatch | BackendRayArrays,
        *,
        packet_size: int = 0,
        coherent_hint: bool | None = None,
        memory_budget_bytes: int | None = None,
        out: dict[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], QueryStats]:
        """Closest-hit returning raw FP32/int32 arrays (avoids FP64 HitBatch conversion cost)."""
        t_e2e0 = time.perf_counter()
        rb = rays if isinstance(rays, BackendRayArrays) else BackendRayArrays.from_ray_batch(rays)
        n = len(rb)
        if out is None:
            out = {
                "t": np.empty(n, dtype=np.float32),
                "prim_id": np.empty(n, dtype=np.int32),
                "geom_id": np.empty(n, dtype=np.int32),
                "u": np.empty(n, dtype=np.float32),
                "v": np.empty(n, dtype=np.float32),
            }

        step = batch_size_for_budget(n, CLOSEST_BYTES_PER_RAY, memory_budget_bytes)
        trav_s = 0.0
        total_hits = 0
        batches = 0
        last_q = None

        if n == 0:
            last_q = self._session.closest_hit_into(
                rb.origins, rb.directions, rb.tmin, rb.tmax,
                out["t"], out["prim_id"], out["geom_id"], out["u"], out["v"],
                packet_size, coherent_hint,
            )  # fmt: skip
            batches = 1
        else:
            for start in range(0, n, step):
                stop = min(start + step, n)
                sub = rb if (start == 0 and stop == n) else rb.slice(start, stop)
                q = self._session.closest_hit_into(
                    sub.origins, sub.directions, sub.tmin, sub.tmax,
                    out["t"][start:stop], out["prim_id"][start:stop],
                    out["geom_id"][start:stop], out["u"][start:stop], out["v"][start:stop],
                    packet_size, coherent_hint,
                )  # fmt: skip
                trav_s += q.traversal_time_s
                total_hits += q.num_hits
                batches += 1
                last_q = q

        e2e_s = time.perf_counter() - t_e2e0
        assert last_q is not None
        stats = QueryStats(
            traversal_time_s=trav_s,
            end_to_end_time_s=e2e_s,
            num_rays=n,
            num_hits=total_hits,
            num_threads=last_q.num_threads,
            packet_size=last_q.packet_size,
            coherent_hint=last_q.coherent_hint,
            query_type="closest",
            timing_method=last_q.timing_method,
            batches=batches,
        )
        return out, stats

    def closest_hit(
        self,
        rays: RayBatch | BackendRayArrays,
        *,
        packet_size: int = 0,
        coherent_hint: bool | None = None,
        memory_budget_bytes: int | None = None,
    ) -> tuple[HitBatch, QueryStats]:
        raw, stats = self.closest_hit_raw(
            rays,
            packet_size=packet_size,
            coherent_hint=coherent_hint,
            memory_budget_bytes=memory_budget_bytes,
        )
        hits = HitBatch(
            t=raw["t"],
            prim_id=raw["prim_id"],
            geom_id=raw["geom_id"],
            u=raw["u"],
            v=raw["v"],
        )
        return hits, stats

    def any_hit(
        self,
        rays: RayBatch | BackendRayArrays,
        *,
        packet_size: int = 0,
        coherent_hint: bool | None = None,
        memory_budget_bytes: int | None = None,
        out: np.ndarray | None = None,
    ) -> tuple[np.ndarray, QueryStats]:
        t_e2e0 = time.perf_counter()
        rb = rays if isinstance(rays, BackendRayArrays) else BackendRayArrays.from_ray_batch(rays)
        n = len(rb)
        if out is None:
            out = np.empty(n, dtype=np.bool_)

        step = batch_size_for_budget(n, ANY_BYTES_PER_RAY, memory_budget_bytes)
        trav_s = 0.0
        total_hits = 0
        batches = 0
        last_q = None

        if n == 0:
            last_q = self._session.any_hit_into(
                rb.origins, rb.directions, rb.tmin, rb.tmax, out, packet_size, coherent_hint
            )
            batches = 1
        else:
            for start in range(0, n, step):
                stop = min(start + step, n)
                sub = rb if (start == 0 and stop == n) else rb.slice(start, stop)
                q = self._session.any_hit_into(
                    sub.origins, sub.directions, sub.tmin, sub.tmax,
                    out[start:stop], packet_size, coherent_hint,
                )  # fmt: skip
                trav_s += q.traversal_time_s
                total_hits += q.num_hits
                batches += 1
                last_q = q

        e2e_s = time.perf_counter() - t_e2e0
        assert last_q is not None
        stats = QueryStats(
            traversal_time_s=trav_s,
            end_to_end_time_s=e2e_s,
            num_rays=n,
            num_hits=total_hits,
            num_threads=last_q.num_threads,
            packet_size=last_q.packet_size,
            coherent_hint=last_q.coherent_hint,
            query_type="any",
            timing_method=last_q.timing_method,
            batches=batches,
        )
        return out, stats
