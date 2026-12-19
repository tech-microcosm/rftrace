"""NVIDIA OptiX 9.1 GPU ray-tracing backend (ADR-006, ADR-007, ADR-008, ADR-009)."""

from __future__ import annotations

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
_OPTIX_MOD = None


def _find_cuda_bin_dir() -> Path | None:
    env_dir = os.environ.get("CUDA_PATH")
    if env_dir and (Path(env_dir) / "bin").is_dir():
        return Path(env_dir) / "bin"
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ) as k:
                val = Path(str(winreg.QueryValueEx(k, "CUDA_PATH")[0])) / "bin"
                if val.is_dir():
                    return val
        except OSError:
            pass
    return None


def _load_native():
    global _OPTIX_MOD
    if _OPTIX_MOD is not None:
        return _OPTIX_MOD
    if sys.platform == "win32":
        cuda_bin = _find_cuda_bin_dir()
        if cuda_bin is not None and not _DLL_HANDLES:
            _DLL_HANDLES.append(os.add_dll_directory(str(cuda_bin)))
    from rftrace import _optix

    _OPTIX_MOD = _optix
    return _OPTIX_MOD


class OptiXBackend(RayTracingBackend):
    """NVIDIA OptiX 9.1 GPU backend wrapping the native ``rftrace._optix`` extension.

    Triangles are traced two-sided in FP32 with hardware ray-triangle intersection.
    Launches are automatically chunked under ``max_rays_per_launch`` and ``ray_budget_bytes``
    to stay well below the Windows WDDM TDR timeout (~2 s) and within the GPU's VRAM budget.
    """

    def __init__(
        self,
        *,
        build_preference: str = "fast_trace",
        compact: bool = True,
        max_rays_per_launch: int = 500_000,
        ray_budget_bytes: int = 512 * 1024 * 1024,
        max_vram_bytes: int = 0,
        validation_mode: bool = False,
    ) -> None:
        mod = _load_native()
        cfg = mod.OptiXConfig()
        cfg.build_preference = build_preference
        cfg.compact = compact
        cfg.max_rays_per_launch = int(max_rays_per_launch)
        cfg.ray_budget_bytes = int(ray_budget_bytes)
        cfg.max_vram_bytes = int(max_vram_bytes)
        cfg.validation_mode = bool(validation_mode)
        self._config = {
            "build_preference": build_preference,
            "compact": compact,
            "max_rays_per_launch": int(max_rays_per_launch),
            "ray_budget_bytes": int(ray_budget_bytes),
            "max_vram_bytes": int(max_vram_bytes),
            "validation_mode": bool(validation_mode),
        }
        self._session = mod.OptiXSession(cfg)

    @property
    def config(self) -> dict[str, object]:
        return dict(self._config)

    @property
    def has_scene(self) -> bool:
        return bool(self._session.has_scene())

    def resident_device_bytes(self) -> int:
        return int(self._session.resident_device_bytes())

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

    def release_ray_buffers(self) -> None:
        self._session.release_ray_buffers()

    def _effective_batch_rays(self, n: int, bytes_per_ray: int, budget: int | None) -> int:
        if n == 0:
            return 0
        max_launch = int(self._config["max_rays_per_launch"])
        if budget is None or budget <= 0:
            return min(n, max_launch)
        return min(n, max_launch, batch_size_for_budget(n, bytes_per_ray, budget))

    def closest_hit_raw(
        self,
        rays: RayBatch | BackendRayArrays,
        *,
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

        step = self._effective_batch_rays(n, CLOSEST_BYTES_PER_RAY, memory_budget_bytes)
        trav_s = 0.0
        h2d_s = 0.0
        d2h_s = 0.0
        total_hits = 0
        batches = 0
        peak_bytes = 0
        last_q = None

        if n == 0:
            last_q = self._session.closest_hit_into(
                rb.origins, rb.directions, rb.tmin, rb.tmax,
                out["t"], out["prim_id"], out["geom_id"], out["u"], out["v"],
            )  # fmt: skip
            batches = 1
            peak_bytes = last_q.device_peak_bytes
        else:
            max_launch = int(self._config["max_rays_per_launch"])
            for start in range(0, n, step):
                stop = min(start + step, n)
                sub = rb if (start == 0 and stop == n) else rb.slice(start, stop)
                q = self._session.closest_hit_into(
                    sub.origins, sub.directions, sub.tmin, sub.tmax,
                    out["t"][start:stop], out["prim_id"][start:stop],
                    out["geom_id"][start:stop], out["u"][start:stop], out["v"][start:stop],
                )  # fmt: skip
                trav_s += q.traversal_time_s
                h2d_s += q.h2d_time_s
                d2h_s += q.d2h_time_s
                total_hits += q.num_hits
                peak_bytes = max(peak_bytes, q.device_peak_bytes)
                batches += max(1, (len(sub) + max_launch - 1) // max_launch)
                last_q = q

        e2e_s = time.perf_counter() - t_e2e0
        assert last_q is not None
        stats = QueryStats(
            traversal_time_s=trav_s,
            end_to_end_time_s=e2e_s,
            h2d_time_s=h2d_s,
            d2h_time_s=d2h_s,
            num_rays=n,
            num_hits=total_hits,
            device_peak_bytes=peak_bytes,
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
        memory_budget_bytes: int | None = None,
    ) -> tuple[HitBatch, QueryStats]:
        raw, stats = self.closest_hit_raw(rays, memory_budget_bytes=memory_budget_bytes)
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
        memory_budget_bytes: int | None = None,
        out: np.ndarray | None = None,
    ) -> tuple[np.ndarray, QueryStats]:
        t_e2e0 = time.perf_counter()
        rb = rays if isinstance(rays, BackendRayArrays) else BackendRayArrays.from_ray_batch(rays)
        n = len(rb)
        if out is None:
            out = np.empty(n, dtype=np.bool_)

        step = self._effective_batch_rays(n, ANY_BYTES_PER_RAY, memory_budget_bytes)
        trav_s = 0.0
        h2d_s = 0.0
        d2h_s = 0.0
        total_hits = 0
        batches = 0
        peak_bytes = 0
        last_q = None

        if n == 0:
            last_q = self._session.any_hit_into(rb.origins, rb.directions, rb.tmin, rb.tmax, out)
            batches = 1
            peak_bytes = last_q.device_peak_bytes
        else:
            max_launch = int(self._config["max_rays_per_launch"])
            for start in range(0, n, step):
                stop = min(start + step, n)
                sub = rb if (start == 0 and stop == n) else rb.slice(start, stop)
                q = self._session.any_hit_into(
                    sub.origins, sub.directions, sub.tmin, sub.tmax, out[start:stop]
                )
                trav_s += q.traversal_time_s
                h2d_s += q.h2d_time_s
                d2h_s += q.d2h_time_s
                total_hits += q.num_hits
                peak_bytes = max(peak_bytes, q.device_peak_bytes)
                batches += max(1, (len(sub) + max_launch - 1) // max_launch)
                last_q = q

        e2e_s = time.perf_counter() - t_e2e0
        assert last_q is not None
        stats = QueryStats(
            traversal_time_s=trav_s,
            end_to_end_time_s=e2e_s,
            h2d_time_s=h2d_s,
            d2h_time_s=d2h_s,
            num_rays=n,
            num_hits=total_hits,
            device_peak_bytes=peak_bytes,
            num_threads=last_q.num_threads,
            packet_size=last_q.packet_size,
            coherent_hint=last_q.coherent_hint,
            query_type="any",
            timing_method=last_q.timing_method,
            batches=batches,
        )
        return out, stats
