"""Backend-neutral scene: merged FP64 mesh, per-face geometry IDs, local origin, materials.

Frames (ADR-010, PROJECT.md §4 precision policy): ``mesh.vertices`` are stored in a
scene-local frame; the corresponding world/parent-frame position is ``vertices + origin``.
All rays, hits, and tolerances in M1 are expressed in the scene-local frame. Backends consume
the FP32 arrays from :meth:`Scene.backend_arrays`, derived by round-to-nearest from the FP64
local coordinates (never from large world coordinates).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from rftrace.scene.mesh import MeshError, TriangleMesh
from rftrace.util.checksum import array_sha256, arrays_sha256


@dataclass(frozen=True)
class BackendGeometry:
    """FP32 arrays consumed by acceleration backends (C-contiguous, read-only).

    ``vertices`` ``(N, 3)`` float32; ``indices`` ``(M, 3)`` uint32 (Embree ``RTC_FORMAT_UINT3`` /
    OptiX ``OPTIX_INDICES_FORMAT_UNSIGNED_INT3``); ``geom_ids`` ``(M,)`` uint32.
    """

    vertices: np.ndarray
    indices: np.ndarray
    geom_ids: np.ndarray

    def checksums(self) -> dict[str, str]:
        arrays = {"vertices": self.vertices, "indices": self.indices, "geom_ids": self.geom_ids}
        return {
            **{k: array_sha256(v) for k, v in arrays.items()},
            "geometry": arrays_sha256(arrays),
        }


@dataclass(frozen=True, eq=False)
class Scene:
    """A merged triangle mesh with per-face geometry IDs and a material table.

    Attributes:
        mesh: merged FP64 mesh in the scene-local frame.
        geom_ids: ``(M,)`` int32 ID of the input geometry each face came from (≥ 0).
        origin: ``(3,)`` float64 position of the local origin in the world/parent frame (m).
        materials: material names indexed by ``mesh.material_ids``. Placeholder until the
            material model (M6/M7) defines electromagnetic parameters.
        metadata: provenance (generator name, parameters, seed, triangle counts).
    """

    mesh: TriangleMesh
    geom_ids: np.ndarray
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    materials: tuple[str, ...] = ("default",)
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        geom_ids = np.array(self.geom_ids, dtype=np.int32, copy=True)
        if geom_ids.shape != (self.mesh.n_faces,):
            raise MeshError(f"geom_ids must have shape ({self.mesh.n_faces},)")
        if geom_ids.size and geom_ids.min() < 0:
            raise MeshError("geom_ids must be >= 0")
        origin = np.array(self.origin, dtype=np.float64, copy=True).reshape(3)
        if not np.all(np.isfinite(origin)):
            raise MeshError("origin must be finite")
        if self.mesh.n_faces and self.mesh.material_ids.max() >= len(self.materials):
            raise MeshError("material_ids reference entries beyond the material table")
        geom_ids.flags.writeable = False
        origin.flags.writeable = False
        object.__setattr__(self, "geom_ids", geom_ids)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "materials", tuple(self.materials))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @classmethod
    def from_meshes(
        cls,
        meshes: Sequence[TriangleMesh],
        *,
        origin: Sequence[float] | Literal["aabb_center"] | None = None,
        materials: Sequence[str] = ("default",),
        metadata: Mapping[str, object] | None = None,
    ) -> Scene:
        """Merge world-frame meshes; mesh ``i`` gets ``geom_id = i``.

        ``origin`` selects the local origin: ``None`` (world origin), an explicit point, or
        ``"aabb_center"`` (centre of the merged AABB, the recommended choice for large
        coordinates). Vertices are shifted by ``-origin`` in FP64.
        """
        merged = TriangleMesh.concatenate(list(meshes))
        geom_ids = np.repeat(np.arange(len(meshes), dtype=np.int32), [m.n_faces for m in meshes])
        if isinstance(origin, str):
            if origin != "aabb_center":
                raise ValueError(f"unknown origin mode {origin!r}")
            lo, hi = merged.aabb()
            o = 0.5 * (lo + hi)
        else:
            o = np.zeros(3) if origin is None else np.asarray(origin, dtype=np.float64)
        local = merged.transformed(translation=-o) if np.any(o) else merged
        return cls(local, geom_ids, o, tuple(materials), metadata or {})

    @property
    def n_triangles(self) -> int:
        return self.mesh.n_faces

    def aabb(self) -> np.ndarray:
        """Scene-local ``(2, 3)`` bounding box."""
        return self.mesh.aabb()

    def diagonal(self) -> float:
        """Scene AABB diagonal ``D`` (m), the scale for GB-1 / V-G tolerances."""
        return self.mesh.diagonal()

    def world_vertices(self) -> np.ndarray:
        return self.mesh.vertices + self.origin

    def backend_arrays(self) -> BackendGeometry:
        """FP32 vertices (round-to-nearest from FP64 local coordinates) and uint32 indices."""

        def ro(a: np.ndarray) -> np.ndarray:
            a = np.ascontiguousarray(a)
            a.flags.writeable = False
            return a

        return BackendGeometry(
            vertices=ro(self.mesh.vertices.astype(np.float32)),
            indices=ro(self.mesh.faces.astype(np.uint32)),
            geom_ids=ro(self.geom_ids.astype(np.uint32)),
        )

    def checksums(self) -> dict[str, str]:
        """SHA-256 of the canonical FP64 scene arrays (GB-1 provenance)."""
        arrays = {
            "vertices": self.mesh.vertices,
            "faces": self.mesh.faces,
            "material_ids": self.mesh.material_ids,
            "geom_ids": self.geom_ids,
            "origin": self.origin,
        }
        return {**{k: array_sha256(v) for k, v in arrays.items()}, "scene": arrays_sha256(arrays)}
