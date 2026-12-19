"""FP64 brute-force ray–triangle reference intersector (docs/geometry.md §5).

Vectorized Möller–Trumbore over all (ray, triangle) pairs, chunked so that the temporary
working set stays below a memory budget. This is the correctness reference for every
backend (V-G-04/05, GB-1 A1); it is O(R·M) and intended for small scenes (GB-1 accuracy runs
use M ≤ 1e4, R ≤ 1e5).

Conventions:
- **Two-sided:** no back-face culling (RF needs both sides of every surface). The sign of
  the determinant is ignored.
- **Closed triangle:** a hit requires ``u >= 0``, ``v >= 0``, ``u + v <= 1`` (edges and
  vertices included). Inclusivity is evaluated on FP64-rounded barycentrics, so a ray
  through an edge may hit zero, one, or both adjacent triangles; the reference is **not**
  watertight (V-G-07 quantifies this). Such rays are flagged non-robust (edge margin ≈ 0).
- **Closed interval:** ``tmin <= t <= tmax``.
- **Parallel rays:** ``|det| <= 1e-14 · |e1| · |e2|`` is a miss (``|det| / (|e1||e2|)`` bounds
  the sine of the angle between the ray and the triangle plane, scaled by the triangle's
  shape; the threshold is ~45 ulps). Rays lying in the triangle plane therefore never hit.
- **Closest hit:** smallest ``t``; exact ties resolve to the lowest primitive index.
- **Any hit:** reports the valid hit with the lowest primitive index (deterministic). Other
  backends may report any valid hit, so only the hit/miss mask is comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from rftrace.rays.batch import HitBatch, RayBatch
from rftrace.scene.mesh import TriangleMesh
from rftrace.scene.scene import Scene

PARALLEL_REL_TOL = 1e-14
BYTES_PER_PAIR = 192  # conservative estimate of live float64/bool temporaries per (ray, triangle)
DEFAULT_MEMORY_BUDGET = 256 * 1024**2

#: GB-1 non-robust classification thresholds (benchmarks/README.md).
EDGE_MARGIN_TOL = 1e-4
GAP_REL_TOL = 1e-4


@dataclass(frozen=True)
class Robustness:
    """Per-ray robustness data for closest-hit queries (GB-1 robust/non-robust split).

    ``edge_margin``: ``min(u, v, 1 - u - v)`` of the closest hit (barycentric distance to the
    nearest edge; NaN on miss). ``second_t``: ``t`` of the second-nearest valid hit on a
    different triangle (``+inf`` if none).
    """

    edge_margin: np.ndarray
    second_t: np.ndarray

    def gap(self, hits: HitBatch) -> np.ndarray:
        """``second_t − t`` (``+inf`` if there is no second hit, NaN on miss)."""
        with np.errstate(invalid="ignore"):
            return np.where(hits.hit, self.second_t - hits.t, np.nan)

    def non_robust(
        self,
        hits: HitBatch,
        diagonal: float,
        *,
        margin_tol: float = EDGE_MARGIN_TOL,
        gap_rel_tol: float = GAP_REL_TOL,
    ) -> np.ndarray:
        """Hit rays whose closest hit is within ``margin_tol`` of an edge or whose two nearest
        hits are closer than ``gap_rel_tol · D``. Misses are never flagged."""
        gap = self.gap(hits)
        with np.errstate(invalid="ignore"):
            return hits.hit & ((self.edge_margin < margin_tol) | (gap < gap_rel_tol * diagonal))


def _moller_trumbore(o, d, v0, e1, e2, eps_det):
    """Pairwise MT for rays ``(r, 3)`` × triangles ``(c, 3)``; returns ``t, u, v, inside``."""
    ox, oy, oz = (o[:, k : k + 1] for k in range(3))
    dx, dy, dz = (d[:, k : k + 1] for k in range(3))
    ax, ay, az = (v0[None, :, k] for k in range(3))
    e1x, e1y, e1z = (e1[None, :, k] for k in range(3))
    e2x, e2y, e2z = (e2[None, :, k] for k in range(3))
    px = dy * e2z - dz * e2y
    py = dz * e2x - dx * e2z
    pz = dx * e2y - dy * e2x
    det = e1x * px + e1y * py + e1z * pz
    sx, sy, sz = ox - ax, oy - ay, oz - az
    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (sx * px + sy * py + sz * pz) / det
        v = (dx * qx + dy * qy + dz * qz) / det
        t = (e2x * qx + e2y * qy + e2z * qz) / det
        # det == 0 gives ±inf/NaN in u, v, t; those pairs are excluded by the parallel test.
        inside = (np.abs(det) > eps_det[None, :]) & (u >= 0) & (v >= 0) & (u + v <= 1)
    return t, u, v, inside


def intersect(
    geometry: Scene | TriangleMesh,
    rays: RayBatch,
    *,
    query: Literal["closest", "any"] = "closest",
    memory_budget_bytes: int = DEFAULT_MEMORY_BUDGET,
    robustness: bool = False,
) -> HitBatch | tuple[HitBatch, Robustness]:
    """Intersect ``rays`` with all triangles in FP64 (scene-local frame).

    Returns a :class:`HitBatch`; with ``robustness=True`` (closest-hit only) also a
    :class:`Robustness` record. Results do not depend on ``memory_budget_bytes``.
    """
    if query not in ("closest", "any"):
        raise ValueError(f"query must be 'closest' or 'any', got {query!r}")
    if robustness and query != "closest":
        raise ValueError("robustness data is defined for closest-hit queries only")
    if isinstance(geometry, Scene):
        mesh, geom_ids = geometry.mesh, geometry.geom_ids
    else:
        mesh, geom_ids = geometry, np.zeros(geometry.n_faces, np.int32)

    n_rays, n_tri = len(rays), mesh.n_faces
    best_t = np.full(n_rays, np.inf)
    best_p = np.full(n_rays, -1, np.int64)
    best_u = np.full(n_rays, np.nan)
    best_v = np.full(n_rays, np.nan)
    second = np.full(n_rays, np.inf)

    if n_rays and n_tri:
        v0, v1, v2 = mesh.triangle_vertices()
        e1, e2 = v1 - v0, v2 - v0
        eps_det = PARALLEL_REL_TOL * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
        pairs = max(1, int(memory_budget_bytes) // BYTES_PER_PAIR)
        tc = min(n_tri, pairs)
        rc = max(1, min(n_rays, pairs // tc))
        for r0 in range(0, n_rays, rc):
            rows_all = np.arange(r0, min(r0 + rc, n_rays))
            for c0 in range(0, n_tri, tc):
                c1 = min(c0 + tc, n_tri)
                rows = rows_all if query == "closest" else rows_all[best_p[rows_all] < 0]
                if rows.size == 0:
                    break
                t, u, v, ok = _moller_trumbore(
                    rays.origins[rows], rays.directions[rows],
                    v0[c0:c1], e1[c0:c1], e2[c0:c1], eps_det[c0:c1],
                )  # fmt: skip
                ok &= (t >= rays.tmin[rows, None]) & (t <= rays.tmax[rows, None])
                local = np.arange(rows.size)
                if query == "any":
                    has = ok.any(axis=1)
                    j = np.argmax(ok, axis=1)  # first (lowest-index) valid hit
                    sel = rows[has]
                    best_t[sel] = t[local[has], j[has]]
                    best_p[sel] = c0 + j[has]
                    best_u[sel] = u[local[has], j[has]]
                    best_v[sel] = v[local[has], j[has]]
                    continue
                tt = np.where(ok, t, np.inf)
                j = np.argmin(tt, axis=1)  # first minimum -> lowest index on ties
                tj = tt[local, j]
                if robustness:
                    if tt.shape[1] >= 2:
                        c2 = np.partition(tt, 1, axis=1)[:, 1]
                    else:
                        c2 = np.full(rows.size, np.inf)
                    b1 = best_t[rows]
                    second[rows] = np.minimum(np.minimum(np.maximum(b1, tj), second[rows]), c2)
                better = tj < best_t[rows]  # strict: earlier chunks win ties
                sel = rows[better]
                best_t[sel] = tj[better]
                best_p[sel] = c0 + j[better]
                best_u[sel] = u[local[better], j[better]]
                best_v[sel] = v[local[better], j[better]]

    hit = best_p >= 0
    hits = HitBatch(
        t=best_t,
        prim_id=best_p,
        geom_id=np.where(hit, geom_ids[np.maximum(best_p, 0)] if n_tri else -1, -1),
        u=best_u,
        v=best_v,
    )
    if not robustness:
        return hits
    margin = np.where(hit, np.minimum(np.minimum(best_u, best_v), 1.0 - best_u - best_v), np.nan)
    return hits, Robustness(edge_margin=margin, second_t=second)
