"""Indexed triangle mesh: the canonical FP64 geometry representation (docs/geometry.md §2).

Conventions (ADR-010): SI units (metres), right-handed z-up frame; closed surfaces have
outward-facing normals with counter-clockwise winding seen from outside, i.e. the geometric
normal is ``(v1 - v0) × (v2 - v0)``.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field

import numpy as np

from rftrace.util.checksum import array_sha256, arrays_sha256

#: Default threshold on ``2·area / L_max²`` (≈ triangle height / longest edge) below which a
#: face is degenerate. Scale invariant; 1e-12 is ~4500 FP64 ulps — anything thinner has no
#: meaningful FP64 normal.
DEGENERATE_REL_TOL = 1e-12


class MeshError(ValueError):
    """Raised when mesh arrays violate the data contract."""


def _readonly(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


@dataclass(frozen=True, eq=False)
class TriangleMesh:
    """Indexed triangle mesh.

    Attributes:
        vertices: ``(N, 3)`` float64 positions in metres (scene-local frame).
        faces: ``(M, 3)`` int32 vertex indices; winding defines the geometric normal.
        material_ids: ``(M,)`` int32 indices into the owning scene's material table (≥ 0).

    Arrays are copied to C-contiguous canonical dtypes and made read-only. Construction
    validates shapes, finiteness, index bounds, and (unless ``allow_degenerate``) rejects
    degenerate faces.
    """

    vertices: np.ndarray
    faces: np.ndarray
    material_ids: np.ndarray = field(default=None)  # type: ignore[assignment]
    allow_degenerate: InitVar[bool] = False

    def __post_init__(self, allow_degenerate: bool) -> None:
        vertices = np.array(self.vertices, dtype=np.float64, order="C", copy=True)
        faces_in = np.asarray(self.faces)
        if faces_in.size and not np.issubdtype(faces_in.dtype, np.integer):
            raise MeshError(f"faces must be integer, got {faces_in.dtype}")
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise MeshError(f"vertices must have shape (N, 3), got {vertices.shape}")
        if faces_in.ndim != 2 or faces_in.shape[1] != 3:
            raise MeshError(f"faces must have shape (M, 3), got {faces_in.shape}")
        n, m = len(vertices), len(faces_in)
        if n > np.iinfo(np.int32).max:
            raise MeshError("too many vertices for int32 indices")
        if m and (faces_in.min() < 0 or faces_in.max() >= n):
            raise MeshError(f"face indices out of bounds [0, {n})")
        faces = np.array(faces_in, dtype=np.int32, order="C", copy=True)
        mids = np.zeros(m, np.int32) if self.material_ids is None else self.material_ids
        mids_in = np.asarray(mids)
        if mids_in.shape != (m,):
            raise MeshError(f"material_ids must have shape ({m},), got {mids_in.shape}")
        if m and not np.issubdtype(mids_in.dtype, np.integer):
            raise MeshError(f"material_ids must be integer, got {mids_in.dtype}")
        if m and mids_in.min() < 0:
            raise MeshError("material_ids must be >= 0")
        if not np.all(np.isfinite(vertices)):
            raise MeshError("vertices contain non-finite values")
        object.__setattr__(self, "vertices", _readonly(vertices))
        object.__setattr__(self, "faces", _readonly(faces))
        object.__setattr__(
            self, "material_ids", _readonly(np.array(mids_in, dtype=np.int32, copy=True))
        )
        if not allow_degenerate:
            bad = np.flatnonzero(self.degenerate_faces())
            if bad.size:
                raise MeshError(
                    f"{bad.size} degenerate face(s), first indices {bad[:5].tolist()}; "
                    "pass allow_degenerate=True to keep them"
                )

    # ------------------------------------------------------------------ basic properties
    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    def triangle_vertices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(v0, v1, v2)``, each ``(M, 3)`` float64."""
        f = self.faces
        return self.vertices[f[:, 0]], self.vertices[f[:, 1]], self.vertices[f[:, 2]]

    def aabb(self) -> np.ndarray:
        """``(2, 3)`` array ``[min, max]`` over referenced vertices (all vertices if no faces)."""
        used = self.vertices[np.unique(self.faces)] if self.n_faces else self.vertices
        if len(used) == 0:
            raise MeshError("empty mesh has no bounding box")
        return np.stack([used.min(axis=0), used.max(axis=0)])

    def diagonal(self) -> float:
        """AABB diagonal length ``D`` (m): the length scale for geometric tolerances."""
        lo, hi = self.aabb()
        return float(np.linalg.norm(hi - lo))

    def face_cross(self) -> np.ndarray:
        """Unnormalized geometric normals ``(v1 - v0) × (v2 - v0)`` (length = 2·area)."""
        v0, v1, v2 = self.triangle_vertices()
        return np.cross(v1 - v0, v2 - v0)

    def face_areas(self) -> np.ndarray:
        return 0.5 * np.linalg.norm(self.face_cross(), axis=1)

    def face_normals(self) -> np.ndarray:
        """Unit geometric normals (NaN rows for degenerate faces)."""
        c = self.face_cross()
        with np.errstate(invalid="ignore", divide="ignore"):
            return c / np.linalg.norm(c, axis=1, keepdims=True)

    def degenerate_faces(self, rel_tol: float = DEGENERATE_REL_TOL) -> np.ndarray:
        """Boolean mask of faces with repeated indices or ``2·area <= rel_tol · L_max²``."""
        f = self.faces
        repeated = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
        v0, v1, v2 = self.triangle_vertices()
        lmax2 = np.max(
            np.stack(
                [
                    np.sum((v1 - v0) ** 2, axis=1),
                    np.sum((v2 - v1) ** 2, axis=1),
                    np.sum((v0 - v2) ** 2, axis=1),
                ]
            ),
            axis=0,
        )
        twice_area = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        return repeated | (twice_area <= rel_tol * lmax2)

    def is_closed_oriented(self) -> bool:
        """True if every edge is shared by exactly two faces with opposite orientation.

        This is the condition for a closed, consistently oriented 2-manifold surface (vertex
        sharing is required: unshared duplicate vertices make the mesh open).
        """
        if self.n_faces == 0:
            return False
        f = self.faces.astype(np.int64)
        directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        n = np.int64(self.n_vertices)
        keys = directed[:, 0] * n + directed[:, 1]
        if np.unique(keys).size != keys.size:  # an edge used twice in the same direction
            return False
        reverse = directed[:, 1] * n + directed[:, 0]
        return bool(np.all(np.isin(reverse, keys)))

    # --------------------------------------------------------------------- derivations
    def transformed(self, rotation: np.ndarray | None = None, translation=None) -> TriangleMesh:
        """``x' = R x + t``. A rotation with det < 0 would flip winding and is rejected."""
        v = self.vertices
        if rotation is not None:
            r = np.asarray(rotation, dtype=np.float64)
            if r.shape != (3, 3) or np.linalg.det(r) <= 0:
                raise MeshError("rotation must be a proper 3x3 rotation (det > 0)")
            v = v @ r.T
        if translation is not None:
            v = v + np.asarray(translation, dtype=np.float64)
        return TriangleMesh(v, self.faces, self.material_ids, allow_degenerate=True)

    @staticmethod
    def concatenate(meshes: list[TriangleMesh]) -> TriangleMesh:
        """Merge meshes, offsetting indices; face order is preserved (mesh-major)."""
        if not meshes:
            raise MeshError("nothing to concatenate")
        offsets = np.cumsum([0] + [m.n_vertices for m in meshes[:-1]])
        return TriangleMesh(
            np.concatenate([m.vertices for m in meshes]),
            np.concatenate(
                [m.faces.astype(np.int64) + o for m, o in zip(meshes, offsets, strict=True)]
            ),
            np.concatenate([m.material_ids for m in meshes]),
            allow_degenerate=True,
        )

    def checksums(self) -> dict[str, str]:
        arrays = {"vertices": self.vertices, "faces": self.faces, "material_ids": self.material_ids}
        return {**{k: array_sha256(v) for k, v in arrays.items()}, "mesh": arrays_sha256(arrays)}
