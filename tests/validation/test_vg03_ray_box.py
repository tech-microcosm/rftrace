"""V-G-03 — ray–AABB slab method vs hand cases, and FP64 brute force on a box mesh vs slab.

Acceptance (defined before running): exact hit/miss; ``|Δt| ≤ 1e-12 · D`` (box diagonal for
hand cases; scene + origins diagonal for the cross-check). Cross-check hit/miss disagreements
are allowed only for rays whose reported hit point lies within ``1e-9 · D`` of a box edge
(geometrically ambiguous); the count is reported and expected to be zero for random rays.
"""

import numpy as np
import pytest

from rftrace.rays import RayBatch
from rftrace.rays.generators import uniform_directions
from rftrace.reference import intersect, ray_aabb
from rftrace.scene import TriangleMesh
from rftrace.scene.synthetic import _unit_box_template

REL_T = 1e-12
LO, HI = np.array([-1.0, -2.0, -3.0]), np.array([1.0, 2.0, 3.0])
D = float(np.linalg.norm(HI - LO))
S3 = 1 / np.sqrt(3.0)

# name, origin, direction, tmin, tmax, expected t (None = miss)
CASES = [
    ("plus_x", (-5.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0, np.inf, 4.0),
    ("minus_z", (0.0, 0.0, 10.0), (0.0, 0.0, -1.0), 0.0, np.inf, 7.0),
    ("inside_exit", (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.0, np.inf, 2.0),
    ("parallel_outside_slab", (-5.0, 2.5, 0.0), (1.0, 0.0, 0.0), 0.0, np.inf, None),
    ("parallel_on_slab_plane", (-5.0, 2.0, 0.0), (1.0, 0.0, 0.0), 0.0, np.inf, 4.0),
    ("parallel_on_lo_plane", (-5.0, -2.0, 0.0), (1.0, 0.0, 0.0), 0.0, np.inf, 4.0),
    ("parallel_along_edge", (-5.0, 2.0, 3.0), (1.0, 0.0, 0.0), 0.0, np.inf, 4.0),
    ("negative_zero_component", (-5.0, 0.0, 0.0), (1.0, -0.0, -0.0), 0.0, np.inf, 4.0),
    ("origin_on_face_outward", (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0, np.inf, 0.0),
    ("origin_on_face_inward", (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 0.0, np.inf, 0.0),
    ("through_corner", (-2.0, -3.0, -4.0), (S3, S3, S3), 0.0, np.inf, np.sqrt(3.0)),
    ("diagonal_miss", (-5.0, 0.0, 0.0), (np.sqrt(0.5), np.sqrt(0.5), 0.0), 0.0, np.inf, None),
    ("behind", (5.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0, np.inf, None),
    ("tmax_short", (-5.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0, 3.0, None),
    ("tmax_exact", (-5.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0, 4.0, 4.0),
    ("tmin_skips_entry", (-5.0, 0.0, 0.0), (1.0, 0.0, 0.0), 4.5, np.inf, 6.0),
    ("tmin_past_exit", (-5.0, 0.0, 0.0), (1.0, 0.0, 0.0), 7.0, np.inf, None),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_hand_cases(case):
    _, o, d, tmin, tmax, expected = case
    rays = RayBatch(np.array([o]), np.array([d]), tmin, tmax)
    t, t_enter, t_exit = ray_aabb(rays, LO, HI)
    assert not np.isnan(t_enter).any() and not np.isnan(t_exit).any()  # NaN case avoided
    if expected is None:
        assert t[0] == np.inf
    else:
        assert abs(t[0] - expected) <= REL_T * D


def box_mesh(lo, hi) -> TriangleMesh:
    v, f = _unit_box_template(True)
    return TriangleMesh((v + 0.5) * (hi - lo) + lo, f)  # exact: template corners are 0 or 1


def _near_box_edge(p, lo, hi, tol):
    """True where >= 2 coordinates of point p lie within tol of a box face (edge/corner)."""
    at = (np.abs(p - lo) <= tol) | (np.abs(p - hi) <= tol)
    return at.sum(axis=1) >= 2


def test_box_mesh_matches_slab_on_face_targets():
    """Rays aimed from outside at face points at least 1% (of the face size) from any edge."""
    rng = np.random.Generator(np.random.PCG64(11))
    mesh = box_mesh(LO, HI)
    n = 3000
    axis = rng.integers(0, 3, n)
    side = rng.integers(0, 2, n)
    p = LO + rng.uniform(0.01, 0.99, (n, 3)) * (HI - LO)
    p[np.arange(n), axis] = np.where(side == 1, HI[axis], LO[axis])
    normal = np.zeros((n, 3))
    normal[np.arange(n), axis] = np.where(side == 1, 1.0, -1.0)
    w = uniform_directions(rng, n)
    w = np.where((np.einsum("ij,ij->i", w, normal) < 0.2)[:, None], normal, w)  # outer half-space
    dist = rng.uniform(0.5, 20.0, n)
    origins = p + dist[:, None] * w
    rays = RayBatch(origins, -w, 0.0, np.inf)
    t_slab = ray_aabb(rays, LO, HI)[0]
    hits = intersect(mesh, rays)
    dscale = float(np.linalg.norm(np.ptp(np.vstack([origins, LO, HI]), axis=0)))
    assert hits.hit.all() and np.isfinite(t_slab).all()
    assert np.max(np.abs(hits.t - t_slab)) <= REL_T * dscale
    assert np.max(np.abs(hits.t - dist)) <= REL_T * dscale  # and both equal the constructed t


def test_box_mesh_matches_slab_from_inside():
    """Closed mesh: every ray from inside must exit (watertightness of the reference on
    random rays) at the slab exit distance."""
    rng = np.random.Generator(np.random.PCG64(12))
    mesh = box_mesh(LO, HI)
    n = 3000
    origins = LO + rng.uniform(0.05, 0.95, (n, 3)) * (HI - LO)
    rays = RayBatch(origins, uniform_directions(rng, n), 0.0, np.inf)
    t_slab, _, t_exit = ray_aabb(rays, LO, HI)
    hits = intersect(mesh, rays)
    assert hits.hit.all()
    np.testing.assert_array_equal(t_slab, t_exit)
    assert np.max(np.abs(hits.t - t_slab)) <= REL_T * D


def test_box_mesh_matches_slab_random_rays():
    rng = np.random.Generator(np.random.PCG64(13))
    mesh = box_mesh(LO, HI)
    n = 5000
    big_lo, big_hi = 3 * LO, 3 * HI
    origins = big_lo + rng.random((n, 3)) * (big_hi - big_lo)
    rays = RayBatch(origins, uniform_directions(rng, n), 0.0, np.inf)
    t_slab = ray_aabb(rays, LO, HI)[0]
    hits = intersect(mesh, rays)
    dscale = float(np.linalg.norm(big_hi - big_lo))
    slab_hit = np.isfinite(t_slab)
    disagree = slab_hit != hits.hit
    tol = 1e-9 * dscale
    p_slab = rays.origins + np.where(slab_hit, t_slab, 0.0)[:, None] * rays.directions
    p_mesh = hits.points(rays)
    ambiguous = (slab_hit & _near_box_edge(p_slab, LO, HI, tol)) | (
        hits.hit & _near_box_edge(np.nan_to_num(p_mesh), LO, HI, tol)
    )
    assert not np.any(disagree & ~ambiguous)
    assert disagree.sum() == 0  # expected for random rays; nonzero would warrant investigation
    both = slab_hit & hits.hit
    assert 0.1 * n < both.sum() < n
    assert np.max(np.abs(hits.t[both] - t_slab[both])) <= REL_T * dscale
