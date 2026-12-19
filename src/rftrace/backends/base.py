"""Backend-neutral ray-tracing interface, capability descriptors, and stats (ADR-004)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

import numpy as np

from rftrace.rays.batch import HitBatch, RayBatch
from rftrace.scene.scene import BackendGeometry, Scene

#: Bytes per ray for FP32 input rays (32 B) + closest-hit outputs (20 B).
CLOSEST_BYTES_PER_RAY = 32 + 20
#: Bytes per ray for FP32 input rays (32 B) + any-hit output (1 B).
ANY_BYTES_PER_RAY = 32 + 1


@dataclass(frozen=True)
class BackendCapabilities:
    """Explicit backend capability descriptor (ADR-004)."""

    backend_name: str
    backend_version: str
    device_type: str  # "cpu" | "gpu"
    precision: str  # "fp32"
    two_sided: bool
    watertight: bool
    supports_closest_hit: bool
    supports_any_hit: bool
    supports_packet_rays: bool
    supports_analytic_spheres: bool
    max_threads: int
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BuildStats:
    """Timing and memory metrics for one acceleration-structure build."""

    build_time_s: float
    upload_time_s: float
    device_init_time_s: float
    accel_bytes: int
    peak_build_bytes: int
    num_vertices: int
    num_triangles: int
    timing_method: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class QueryStats:
    """Timing and count metrics for one intersection query batch."""

    traversal_time_s: float
    end_to_end_time_s: float
    num_rays: int
    num_hits: int
    num_threads: int
    packet_size: int
    coherent_hint: bool
    query_type: str
    timing_method: str
    batches: int = 1
    h2d_time_s: float = 0.0
    d2h_time_s: float = 0.0
    device_peak_bytes: int = 0

    @property
    def traversal_rays_per_s(self) -> float:
        return self.num_rays / self.traversal_time_s if self.traversal_time_s > 0 else 0.0

    @property
    def end_to_end_rays_per_s(self) -> float:
        return self.num_rays / self.end_to_end_time_s if self.end_to_end_time_s > 0 else 0.0

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["traversal_rays_per_s"] = self.traversal_rays_per_s
        d["end_to_end_rays_per_s"] = self.end_to_end_rays_per_s
        return d


@dataclass(frozen=True)
class BackendRayArrays:
    """FP32 C-contiguous SoA ray arrays consumed directly (zero-copy) by native backends."""

    origins: np.ndarray
    directions: np.ndarray
    tmin: np.ndarray
    tmax: np.ndarray

    @classmethod
    def from_ray_batch(cls, rays: RayBatch) -> BackendRayArrays:
        d = rays.backend_arrays()
        return cls(d["origins"], d["directions"], d["tmin"], d["tmax"])

    def __len__(self) -> int:
        return len(self.origins)

    def slice(self, start: int, stop: int) -> BackendRayArrays:
        return BackendRayArrays(
            np.ascontiguousarray(self.origins[start:stop]),
            np.ascontiguousarray(self.directions[start:stop]),
            np.ascontiguousarray(self.tmin[start:stop]),
            np.ascontiguousarray(self.tmax[start:stop]),
        )


def batch_size_for_budget(n_rays: int, bytes_per_ray: int, budget_bytes: int | None) -> int:
    """Compute rays per sub-batch under a byte budget (aligned down to 8 for SIMD packets)."""
    if n_rays == 0 or budget_bytes is None or budget_bytes <= 0:
        return max(1, n_rays)
    max_rays = max(8, (int(budget_bytes) // bytes_per_ray) & ~7)
    return min(n_rays, max_rays)


class RayTracingBackend(ABC):
    """Minimal backend-neutral geometry acceleration interface (ADR-004)."""

    @abstractmethod
    def capabilities(self) -> BackendCapabilities: ...

    @abstractmethod
    def build(self, scene: Scene | BackendGeometry) -> BuildStats: ...

    @abstractmethod
    def closest_hit(
        self,
        rays: RayBatch | BackendRayArrays,
        *,
        memory_budget_bytes: int | None = None,
    ) -> tuple[HitBatch, QueryStats]: ...

    @abstractmethod
    def any_hit(
        self,
        rays: RayBatch | BackendRayArrays,
        *,
        memory_budget_bytes: int | None = None,
    ) -> tuple[np.ndarray, QueryStats]: ...

    @abstractmethod
    def clear(self) -> None: ...

    def __enter__(self) -> RayTracingBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.clear()
