"""V-G-02 — ray–sphere closed form (stable quadratic) vs hand-derived and exact references.

Acceptance (defined before running): exact hit/miss; ``|Δt| ≤ 1e-12 · D`` where ``D`` is the
diagonal of the AABB enclosing the sphere and the ray origins. Random cases use an exact
reference: the FP64 inputs evaluated in 60-digit decimal arithmetic.
"""

from decimal import Decimal, getcontext

import numpy as np
import pytest

from rftrace.rays import RayBatch
from rftrace.reference import ray_sphere

REL_T = 1e-12
X = (1.0, 0.0, 0.0)


def _diag(center, radius, origins):
    pts = np.vstack([np.asarray(center) - radius, np.asarray(center) + radius, origins])
    return float(np.linalg.norm(np.ptp(pts, axis=0)))


# name, origin, direction, tmin, tmax, center, radius, expected t (None = miss)
CASES = [
    ("through_centre", (-5.0, 0.0, 0.0), X, 0.0, np.inf, (0, 0, 0), 1.0, 4.0),
    ("chord", (-5.0, 0.6, 0.0), X, 0.0, np.inf, (0, 0, 0), 1.0, 4.2),
    ("tangent", (-5.0, 1.0, 0.0), X, 0.0, np.inf, (0, 0, 0), 1.0, 5.0),
    ("near_miss", (-5.0, 1.0 + 1e-9, 0.0), X, 0.0, np.inf, (0, 0, 0), 1.0, None),
    ("inside_centre", (0.0, 0.0, 0.0), X, 0.0, np.inf, (0, 0, 0), 1.0, 1.0),
    ("inside_offset", (0.5, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.0, np.inf, (0, 0, 0), 1.0, 1.5),
    ("behind", (5.0, 0.0, 0.0), X, 0.0, np.inf, (0, 0, 0), 1.0, None),
    ("tmin_skips_entry", (-5.0, 0.0, 0.0), X, 4.5, np.inf, (0, 0, 0), 1.0, 6.0),
    ("tmax_short", (-5.0, 0.0, 0.0), X, 0.0, 3.9, (0, 0, 0), 1.0, None),
    ("tmax_exact", (-5.0, 0.0, 0.0), X, 0.0, 4.0, (0, 0, 0), 1.0, 4.0),
    ("tmin_past_both", (-5.0, 0.0, 0.0), X, 6.5, np.inf, (0, 0, 0), 1.0, None),
    ("origin_on_surface", (-1.0, 0.0, 0.0), X, 0.0, np.inf, (0, 0, 0), 1.0, 0.0),
    ("origin_on_surface_offset", (-1.0, 0.0, 0.0), X, 1e-9, np.inf, (0, 0, 0), 1.0, 2.0),
    ("distant", (0.0, 0.0, 0.0), X, 0.0, np.inf, (1e6, 0, 0), 1.0, 1e6 - 1.0),
    ("distant_chord", (0.0, 0.0, 0.0), X, 0.0, np.inf, (1e6, 0.6, 0), 1.0, 1e6 - 0.8),
    ("small_sphere", (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 0.0, np.inf, (0, 0, 0), 1e-3, 1.0 - 1e-3),
]  # fmt: skip


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_hand_cases(case):
    _, o, d, tmin, tmax, c, r, expected = case
    rays = RayBatch(np.array([o]), np.array([d]), tmin, tmax)
    t = ray_sphere(rays, c, r)[0]
    if expected is None:
        assert t == np.inf
    else:
        assert abs(t - expected) <= REL_T * _diag(c, r, rays.origins)


def _exact_first_hit(o, d, c, r):
    """First root >= 0 of |o + t d - c|² = r² in 60-digit decimal arithmetic (None on miss)."""
    getcontext().prec = 60
    f = [Decimal(float(a)) - Decimal(float(b)) for a, b in zip(o, c, strict=True)]
    dd = [Decimal(float(a)) for a in d]
    a = sum(x * x for x in dd)
    b = sum(x * y for x, y in zip(f, dd, strict=True))
    cc = sum(x * x for x in f) - Decimal(float(r)) ** 2
    disc = b * b - a * cc
    if disc < 0:
        return None
    s = disc.sqrt()
    for root in sorted([(-b - s) / a, (-b + s) / a]):
        if root >= 0:
            return float(root)
    return None


def test_random_against_exact_reference():
    rng = np.random.Generator(np.random.PCG64(7))
    n = 3000
    centers = rng.uniform(-100, 100, (n, 3))
    radii = rng.uniform(0.1, 10, n)
    origins = rng.uniform(-200, 200, (n, 3))
    # aim near the sphere so that ~half the rays hit, including near-tangent ones
    aim = centers + rng.normal(size=(n, 3)) * radii[:, None] * 0.8
    d = aim - origins
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rays = RayBatch(origins, d, 0.0, np.inf)
    hits = 0
    for k in range(n):
        one = RayBatch(origins[k : k + 1], d[k : k + 1], 0.0, np.inf)
        t = ray_sphere(one, centers[k], radii[k])[0]
        ref = _exact_first_hit(origins[k], d[k], centers[k], radii[k])
        dscale = _diag(centers[k], radii[k], origins[k : k + 1])
        if ref is None:
            assert t == np.inf, k
            continue
        hits += 1
        assert abs(t - ref) <= REL_T * dscale, (k, t, ref)
        resid = abs(np.linalg.norm(origins[k] + t * d[k] - centers[k]) - radii[k])
        assert resid <= REL_T * dscale
    assert 0.2 * n < hits < 0.95 * n  # both branches exercised
    assert len(rays) == n


def test_vectorized_matches_scalar():
    rng = np.random.Generator(np.random.PCG64(8))
    o = rng.uniform(-5, 5, (500, 3))
    d = rng.normal(size=(500, 3))
    rays = RayBatch.create(o, d)
    t = ray_sphere(rays, (0.5, -0.5, 0.0), 2.0)
    for k in range(0, 500, 37):
        one = RayBatch(rays.origins[k : k + 1], rays.directions[k : k + 1], 0.0, np.inf)
        assert ray_sphere(one, (0.5, -0.5, 0.0), 2.0)[0] == t[k]
