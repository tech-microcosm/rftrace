"""Custom CUDA BVH traversal backend (M4: per-ray megakernel + wavefront scheduling)."""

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

_CUDA_MOD = None
_DLL_HANDLES: list[object] = []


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


def _find_embree_bin_dir() -> Path | None:
    env_dir = os.environ.get("RFTRACE_EMBREE_BIN")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    for parent in Path(__file__).resolve().parents:
        manifest = parent / "third_party" / "manifest.json"
        if manifest.is_file():
            try:
                import json as _json

                pkg = _json.loads(manifest.read_text(encoding="utf-8"))["packages"]["embree"]
                bin_dir = parent / "third_party" / "downloads" / pkg["extract_dir"] / "bin"
                if bin_dir.is_dir():
                    return bin_dir
            except (OSError, KeyError, ValueError):
                pass
            break
    return None


def _load_native():
    global _CUDA_MOD
    if _CUDA_MOD is not None:
        return _CUDA_MOD
    if sys.platform == "win32":
        cuda_bin = _find_cuda_bin_dir()
        if cuda_bin is not None:
            _DLL_HANDLES.append(os.add_dll_directory(str(cuda_bin)))
        embree_bin = _find_embree_bin_dir()
        if embree_bin is not None:
            _DLL_HANDLES.append(os.add_dll_directory(str(embree_bin)))
    from rftrace import _cuda

    _CUDA_MOD = _cuda
    return _CUDA_MOD


class CudaBackend(RayTracingBackend):
    """Custom CUDA BVH traversal with selectable BVH source and scheduling strategy.

    ``bvh_source``: ``"embree"`` (Embree SAH BVH exported via ``rtcBuildBVH``) or ``"lbvh"``
    (GPU Morton-sorted median-split LBVH). ``scheduler``: ``"per_ray"`` (one thread per ray,
    stack-based megakernel) or ``"wavefront"`` (persistent compaction/queue kernel).
    """

    def __init__(
        self,
        *,
        bvh_source: str = "embree",
        scheduler: str = "per_ray",
        leaf_size: int = 4,
        max_rays_per_launch: int = 500_000,
        ray_budget_bytes: int = 512 * 1024 * 1024,
        max_vram_bytes: int = 0,
    ) -> None:
        mod = _load_native()
        cfg = mod.CudaConfig()
        cfg.bvh_source = bvh_source
        cfg.scheduler = scheduler
        cfg.leaf_size = int(leaf_size)
        cfg.max_rays_per_launch = int(max_rays_per_launch)
        cfg.ray_budget_bytes = int(ray_budget_bytes)
        cfg.max_vram_bytes = int(max_vram_bytes)
        self._config = {
            "bvh_source": bvh_source,
            "scheduler": scheduler,
            "leaf_size": int(leaf_size),
            "max_rays_per_launch": int(max_rays_per_launch),
            "ray_budget_bytes": int(ray_budget_bytes),
            "max_vram_bytes": int(max_vram_bytes),
        }
        self._session = mod.CudaSession(cfg)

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
        trav = h2d = d2h = 0.0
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
                h2d += q.h2d_time_s
                d2h += q.d2h_time_s
                hits += q.num_hits
                peak = max(peak, q.device_peak_bytes)
                batches += 1
                last = q
        stats = QueryStats(
            traversal_time_s=trav,
            end_to_end_time_s=time.perf_counter() - t0,
            h2d_time_s=h2d,
            d2h_time_s=d2h,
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
        trav = h2d = d2h = 0.0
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
                h2d += q.h2d_time_s
                d2h += q.d2h_time_s
                hits += q.num_hits
                peak = max(peak, q.device_peak_bytes)
                batches += 1
                last = q
        stats = QueryStats(
            traversal_time_s=trav,
            end_to_end_time_s=time.perf_counter() - t0,
            h2d_time_s=h2d,
            d2h_time_s=d2h,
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
