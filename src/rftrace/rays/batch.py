"""Backend-neutral ray and hit batches (structure of arrays, FP64; docs/geometry.md §3).

A ray is ``x(t) = origin + t · direction`` with unit ``direction`` and parameter interval
``[tmin, tmax]`` (closed). Because directions are unit vectors, ``t`` is a distance in metres.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rftrace.util.checksum import array_sha256, arrays_sha256

#: Tolerance on ``| |d| - 1 |`` accepted for caller-supplied directions.
UNIT_TOL = 1e-12


def _ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


@dataclass(frozen=True, eq=False)
class RayBatch:
    """``R`` rays: ``origins``, ``directions`` ``(R, 3)`` and ``tmin``, ``tmax`` ``(R,)``, float64.

    Invariants (checked): finite origins/directions, ``| |d| - 1 | <= 1e-12``,
    ``0 <= tmin <= tmax`` with finite ``tmin`` (``tmax`` may be ``+inf``).
    """

    origins: np.ndarray
    directions: np.ndarray
    tmin: np.ndarray
    tmax: np.ndarray

    def __post_init__(self) -> None:
        o = np.array(self.origins, dtype=np.float64, order="C", copy=True)
        d = np.array(self.directions, dtype=np.float64, order="C", copy=True)
        if o.ndim != 2 or o.shape[1] != 3 or d.shape != o.shape:
            raise ValueError(f"origins/directions must both be (R, 3), got {o.shape}, {d.shape}")
        r = len(o)
        tmin = np.array(np.broadcast_to(self.tmin, (r,)), dtype=np.float64, copy=True)
        tmax = np.array(np.broadcast_to(self.tmax, (r,)), dtype=np.float64, copy=True)
        if not (np.all(np.isfinite(o)) and np.all(np.isfinite(d))):
            raise ValueError("origins and directions must be finite")
        if r and np.max(np.abs(np.linalg.norm(d, axis=1) - 1.0)) > UNIT_TOL:
            raise ValueError("directions must be unit vectors (use RayBatch.create to normalize)")
        if not np.all(np.isfinite(tmin)) or np.any(tmin < 0) or np.any(np.isnan(tmax)):
            raise ValueError("tmin must be finite and >= 0; tmax must not be NaN")
        if np.any(tmax < tmin):
            raise ValueError("tmax must be >= tmin")
        for name, a in (("origins", o), ("directions", d), ("tmin", tmin), ("tmax", tmax)):
            object.__setattr__(self, name, _ro(a))

    @classmethod
    def create(cls, origins, directions, tmin=0.0, tmax=np.inf, *, normalize: bool = True):
        """Build a batch, broadcasting a single origin and normalizing directions in FP64."""
        d = np.atleast_2d(np.asarray(directions, dtype=np.float64))
        o = np.broadcast_to(np.asarray(origins, dtype=np.float64), d.shape)
        if normalize:
            n = np.linalg.norm(d, axis=1, keepdims=True)
            if np.any(n == 0):
                raise ValueError("zero-length direction")
            d = d / n
        return cls(o, d, tmin, tmax)

    def __len__(self) -> int:
        return len(self.origins)

    def backend_arrays(self) -> dict[str, np.ndarray]:
        """FP32 copies for backends (round-to-nearest; directions are not renormalized)."""
        return {k: np.ascontiguousarray(getattr(self, k), dtype=np.float32)
                for k in ("origins", "directions", "tmin", "tmax")}  # fmt: skip

    def checksums(self) -> dict[str, str]:
        arrays = {k: getattr(self, k) for k in ("origins", "directions", "tmin", "tmax")}
        return {**{k: array_sha256(v) for k, v in arrays.items()}, "rays": arrays_sha256(arrays)}


@dataclass(frozen=True, eq=False)
class HitBatch:
    """Per-ray hit records.

    ``t`` float64 (``+inf`` on miss); ``prim_id`` int32 (``-1`` on miss); ``geom_id`` int32
    (``-1`` on miss); ``u``, ``v`` float64 barycentrics (``NaN`` on miss) with hit point
    ``(1 - u - v)·v0 + u·v1 + v·v2`` (Embree/OptiX convention).
    """

    t: np.ndarray
    prim_id: np.ndarray
    geom_id: np.ndarray
    u: np.ndarray
    v: np.ndarray

    def __post_init__(self) -> None:
        t = np.array(self.t, dtype=np.float64, copy=True).reshape(-1)
        arrays = {
            "t": t,
            "prim_id": np.array(self.prim_id, dtype=np.int32, copy=True).reshape(-1),
            "geom_id": np.array(self.geom_id, dtype=np.int32, copy=True).reshape(-1),
            "u": np.array(self.u, dtype=np.float64, copy=True).reshape(-1),
            "v": np.array(self.v, dtype=np.float64, copy=True).reshape(-1),
        }
        if any(a.shape != t.shape for a in arrays.values()):
            raise ValueError("all hit arrays must have the same length")
        miss = arrays["prim_id"] < 0
        if np.any(np.isfinite(t[miss])) or np.any(~np.isfinite(t[~miss])):
            raise ValueError("t must be +inf exactly where prim_id == -1")
        for name, a in arrays.items():
            object.__setattr__(self, name, _ro(a))

    @classmethod
    def misses(cls, n: int) -> HitBatch:
        nan = np.full(n, np.nan)
        return cls(np.full(n, np.inf), np.full(n, -1), np.full(n, -1), nan, nan)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def hit(self) -> np.ndarray:
        return self.prim_id >= 0

    def points(self, rays: RayBatch) -> np.ndarray:
        """Hit points ``o + t d`` (NaN rows for misses)."""
        t = np.where(self.hit, self.t, np.nan)
        return rays.origins + t[:, None] * rays.directions
