"""Vulkan ray-tracing backend (M5: VK_KHR_ray_query + VK_KHR_ray_tracing_pipeline)."""

from __future__ import annotations

import time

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

_VULKAN_MOD = None


def _load_native():
    global _VULKAN_MOD
    if _VULKAN_MOD is not None:
        return _VULKAN_MOD
    from rftrace import _vulkan

    _VULKAN_MOD = _vulkan
    return _VULKAN_MOD


class VulkanBackend(RayTracingBackend):
    """Vulkan KHR ray-tracing backend (two-sided FP32 triangles, single BLAS + identity TLAS)."""

    def __init__(
        self,
        *,
        mode: str = "ray_query",
        max_rays_per_launch: int = 500_000,
        validation: bool = False,
    ) -> None:
        mod = _load_native()
        cfg = mod.VulkanConfig()
        cfg.mode = mode
        cfg.max_rays_per_launch = int(max_rays_per_launch)
        cfg.validation = bool(validation)
        self._config = {
            "mode": mode,
            "max_rays_per_launch": int(max_rays_per_launch),
            "validation": bool(validation),
        }
        self._session = mod.VulkanSession(cfg)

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

    def _step(self, n: int, bytes_per_ray: int, budget: int | None) -> int:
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
        t0 = time.perf_counter()
        rb = rays if isinstance(rays, BackendRayArrays) else BackendRayArrays.from_ray_batch(rays)
        n = len(rb)
        if out is None:
            out = {
                "t": np.empty(n, np.float32),
                "prim_id": np.empty(n, np.int32),
                "geom_id": np.empty(n, np.int32),
                "u": np.empty(n, np.float32),
                "v": np.empty(n, np.float32),
            }
        step = self._step(n, CLOSEST_BYTES_PER_RAY, memory_budget_bytes)
        trav = 0.0
        hits = 0
        batches = 0
        peak = 0
        last = None
        if n == 0:
            last = self._session.closest_hit_into(
                rb.origins,
                rb.directions,
                rb.tmin,
                rb.tmax,
                out["t"],
                out["prim_id"],
                out["geom_id"],
                out["u"],
                out["v"],
            )
            batches = 1
            peak = last.device_peak_bytes
        else:
            for start in range(0, n, step):
                stop = min(start + step, n)
                sub = rb if (start == 0 and stop == n) else rb.slice(start, stop)
                q = self._session.closest_hit_into(
                    sub.origins,
                    sub.directions,
                    sub.tmin,
                    sub.tmax,
                    out["t"][start:stop],
                    out["prim_id"][start:stop],
                    out["geom_id"][start:stop],
                    out["u"][start:stop],
                    out["v"][start:stop],
                )
                trav += q.traversal_time_s
                hits += q.num_hits
                peak = max(peak, q.device_peak_bytes)
                batches += 1
                last = q
        assert last is not None
        stats = QueryStats(
            traversal_time_s=trav,
            end_to_end_time_s=time.perf_counter() - t0,
            num_rays=n,
            num_hits=hits,
            device_peak_bytes=peak,
            num_threads=last.num_threads,
            packet_size=last.packet_size,
            coherent_hint=last.coherent_hint,
            query_type="closest",
            timing_method=last.timing_method,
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
        return HitBatch(raw["t"], raw["prim_id"], raw["geom_id"], raw["u"], raw["v"]), stats

    def any_hit(
        self,
        rays: RayBatch | BackendRayArrays,
        *,
        memory_budget_bytes: int | None = None,
        out: np.ndarray | None = None,
    ) -> tuple[np.ndarray, QueryStats]:
        t0 = time.perf_counter()
        rb = rays if isinstance(rays, BackendRayArrays) else BackendRayArrays.from_ray_batch(rays)
        n = len(rb)
        if out is None:
            out = np.empty(n, dtype=np.bool_)
        step = self._step(n, ANY_BYTES_PER_RAY, memory_budget_bytes)
        trav = 0.0
        hits = 0
        batches = 0
        peak = 0
        last = None
        if n == 0:
            last = self._session.any_hit_into(rb.origins, rb.directions, rb.tmin, rb.tmax, out)
            batches = 1
            peak = last.device_peak_bytes
        else:
            for start in range(0, n, step):
                stop = min(start + step, n)
                sub = rb if (start == 0 and stop == n) else rb.slice(start, stop)
                q = self._session.any_hit_into(
                    sub.origins, sub.directions, sub.tmin, sub.tmax, out[start:stop]
                )
                trav += q.traversal_time_s
                hits += q.num_hits
                peak = max(peak, q.device_peak_bytes)
                batches += 1
                last = q
        assert last is not None
        stats = QueryStats(
            traversal_time_s=trav,
            end_to_end_time_s=time.perf_counter() - t0,
            num_rays=n,
            num_hits=hits,
            device_peak_bytes=peak,
            num_threads=last.num_threads,
            packet_size=last.packet_size,
            coherent_hint=last.coherent_hint,
            query_type="any",
            timing_method=last.timing_method,
            batches=batches,
        )
        return out, stats
