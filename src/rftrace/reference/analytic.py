"""Closed-form ray–sphere and ray–AABB references (V-G-02, V-G-03; docs/geometry.md §6).

Both treat the primitive as a closed, two-sided *surface*: the reported ``t`` is the first
surface crossing in ``[tmin, tmax]`` (closed), so a ray starting inside reports the exit
point. Directions must be unit vectors (``RayBatch`` invariant). Misses return ``+inf``.
"""

from __future__ import annotations

import numpy as np

from rftrace.rays.batch import RayBatch


def _first_in_interval(t_lo, t_hi, tmin, tmax):
    """Smallest of ``t_lo <= t_hi`` within ``[tmin, tmax]``, else ``+inf`` (NaN-free inputs)."""
    first = np.where(t_lo >= tmin, t_lo, t_hi)
    return np.where((first >= tmin) & (first <= tmax), first, np.inf)


def ray_sphere(rays: RayBatch, center, radius: float) -> np.ndarray:
    """First intersection of each ray with the sphere ``|x − c| = r``.

    Numerically stable formulation (Haines et al., *Ray Tracing Gems*, ch. 7): with
    ``f = o − c`` and unit ``d``, ``b = −f·d``, the discriminant is evaluated as
    ``Δ = r² − |f + b d|²`` (avoids the cancellation in ``b² − (|f|² − r²)`` for distant
    spheres), and the roots as ``q = b + sign(b)·√Δ``, ``t₁ = c'/q``, ``t₂ = q`` with
    ``c' = |f|² − r²`` (avoids cancellation in ``b ± √Δ``). A tangent ray (``Δ = 0``) hits.
    """
    if radius <= 0:
        raise ValueError("radius must be > 0")
    c = np.asarray(center, dtype=np.float64)
    f = rays.origins - c
    d = rays.directions
    b = -np.einsum("ij,ij->i", f, d)
    perp = f + b[:, None] * d
    disc = radius * radius - np.einsum("ij,ij->i", perp, perp)
    cc = np.einsum("ij,ij->i", f, f) - radius * radius
    hit = disc >= 0
    sq = np.sqrt(np.where(hit, disc, 0.0))
    q = b + np.where(b >= 0, sq, -sq)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(q != 0, cc / q, 0.0)  # q == 0 only if b == 0 and Δ == 0 (then t = 0)
    t2 = q
    t_lo, t_hi = np.minimum(t1, t2), np.maximum(t1, t2)
    t = _first_in_interval(t_lo, t_hi, rays.tmin, rays.tmax)
    return np.where(hit, t, np.inf)


def ray_aabb(rays: RayBatch, lo, hi) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slab-method intersection with the closed box ``[lo, hi]``.

    Returns ``(t, t_enter, t_exit)``: ``t`` is the first surface crossing in ``[tmin, tmax]``
    (``+inf`` on miss); ``t_enter``/``t_exit`` bound the parametric overlap with the box
    (``t_enter > t_exit`` when the line misses).

    **Axis-parallel rays / NaN case.** The textbook slab update ``(lo_i − o_i)/d_i`` with
    ``d_i = 0`` gives ``±inf`` normally, but ``0/0 = NaN`` when the origin lies exactly on the
    slab plane (``o_i = lo_i`` or ``hi_i``); ``0·inf`` gives NaN in the reciprocal form. How
    NaN then propagates through ``min``/``max`` differs between implementations (IEEE
    ``fmin``/``fmax`` drop it, SSE ``minps`` returns its second operand), so backends can
    disagree on such rays. This reference avoids NaN: for ``d_i = 0`` the slab interval is
    ``(−inf, +inf)`` if ``lo_i <= o_i <= hi_i`` (closed, boundary included) and empty
    otherwise.
    """
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    if np.any(hi < lo):
        raise ValueError("box must satisfy lo <= hi")
    o, d = rays.origins, rays.directions
    parallel = d == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = (lo - o) / d
        tb = (hi - o) / d
    inside_slab = (o >= lo) & (o <= hi)
    t_near = np.where(parallel, np.where(inside_slab, -np.inf, np.inf), np.minimum(ta, tb))
    t_far = np.where(parallel, np.where(inside_slab, np.inf, -np.inf), np.maximum(ta, tb))
    t_enter = t_near.max(axis=1)
    t_exit = t_far.min(axis=1)
    overlap = t_enter <= t_exit
    with np.errstate(invalid="ignore"):
        t = _first_in_interval(t_enter, t_exit, rays.tmin, rays.tmax)
    return np.where(overlap, t, np.inf), t_enter, t_exit
