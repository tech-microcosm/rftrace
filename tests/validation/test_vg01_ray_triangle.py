"""V-G-01 — FP64 reference ray–triangle intersection vs hand-derived cases.

Acceptance (docs/validation-plan.md, defined before running): exact hit/miss classification
and ``|Δt| ≤ 1e-12 · D`` with ``D`` the scene AABB diagonal. Barycentrics: ``|Δu|, |Δv| ≤ 1e-12``
for the hand cases (exactly representable inputs) and ``≤ 1e-10`` for the random property test
(condition number bounded by the incidence and triangle-shape limits used there).
"""

import numpy as np
import pytest

from rftrace.rays import RayBatch
from rftrace.reference import intersect
from rftrace.scene import Scene, TriangleMesh

REL_T = 1e-12
TRI = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # z = 0, normal +z
MESH = TriangleMesh(TRI, [[0, 1, 2]])
D = MESH.diagonal()

DOWN, UP = (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)

# name, origin, direction, tmin, tmax, expected (t, u, v) or None for a miss
CASES = [
    ("interior", (0.25, 0.25, 1.0), DOWN, 0.0, np.inf, (1.0, 0.25, 0.25)),
    ("interior_oblique", (0.25 - 2 / 3, 0.25 - 4 / 3, 4 / 3), (1 / 3, 2 / 3, -2 / 3), 0.0, np.inf,
     (2.0, 0.25, 0.25)),
    ("edge_v0v1", (0.5, 0.0, 1.0), DOWN, 0.0, np.inf, (1.0, 0.5, 0.0)),
    ("edge_v0v2", (0.0, 0.5, 1.0), DOWN, 0.0, np.inf, (1.0, 0.0, 0.5)),
    ("edge_hypotenuse", (0.5, 0.5, 1.0), DOWN, 0.0, np.inf, (1.0, 0.5, 0.5)),
    ("vertex_v0", (0.0, 0.0, 1.0), DOWN, 0.0, np.inf, (1.0, 0.0, 0.0)),
    ("vertex_v1", (1.0, 0.0, 1.0), DOWN, 0.0, np.inf, (1.0, 1.0, 0.0)),
    ("vertex_v2", (0.0, 1.0, 1.0), DOWN, 0.0, np.inf, (1.0, 0.0, 1.0)),
    ("outside_edge", (0.5, -1e-9, 1.0), DOWN, 0.0, np.inf, None),
    ("outside_hypotenuse", (0.5 + 1e-9, 0.5, 1.0), DOWN, 0.0, np.inf, None),
    ("outside_far", (2.0, 2.0, 1.0), DOWN, 0.0, np.inf, None),
    ("parallel_above", (-1.0, 0.25, 1.0), (1.0, 0.0, 0.0), 0.0, np.inf, None),
    ("parallel_in_plane", (-1.0, 0.25, 0.0), (1.0, 0.0, 0.0), 0.0, np.inf, None),
    ("back_face", (0.25, 0.25, -1.0), UP, 0.0, np.inf, (1.0, 0.25, 0.25)),
    ("behind_origin", (0.25, 0.25, 1.0), UP, 0.0, np.inf, None),
    ("origin_on_triangle", (0.25, 0.25, 0.0), DOWN, 0.0, np.inf, (0.0, 0.25, 0.25)),
    ("tmax_short", (0.25, 0.25, 1.0), DOWN, 0.0, 0.5, None),
    ("tmax_exact", (0.25, 0.25, 1.0), DOWN, 0.0, 1.0, (1.0, 0.25, 0.25)),
    ("tmin_exact", (0.25, 0.25, 1.0), DOWN, 1.0, np.inf, (1.0, 0.25, 0.25)),
    ("tmin_past", (0.25, 0.25, 1.0), DOWN, 1.0 + 1e-9, np.inf, None),
    ("interval_contains", (0.25, 0.25, 1.0), DOWN, 0.5, 2.0, (1.0, 0.25, 0.25)),
]  # fmt: skip


@pytest.mark.parametrize("query", ["closest", "any"])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_hand_cases(case, query):
    _, o, d, tmin, tmax, expected = case
    rays = RayBatch(np.array([o]), np.array([d]), tmin, tmax)
    h = intersect(MESH, rays, query=query)
    if expected is None:
        assert not h.hit[0] and h.t[0] == np.inf and h.prim_id[0] == -1 and h.geom_id[0] == -1
        return
    t, u, v = expected
    assert h.hit[0] and h.prim_id[0] == 0 and h.geom_id[0] == 0
    assert abs(h.t[0] - t) <= REL_T * D
    assert abs(h.u[0] - u) <= 1e-12 and abs(h.v[0] - v) <= 1e-12


def test_batched_equals_individual():
    rays = RayBatch(
        np.array([c[1] for c in CASES]),
        np.array([c[2] for c in CASES]),
        np.array([c[3] for c in CASES]),
        np.array([c[4] for c in CASES]),
    )
    h = intersect(MESH, rays)
    assert h.hit.tolist() == [c[5] is not None for c in CASES]


def _stack(*triangles):
    v = np.concatenate(triangles)
    return TriangleMesh(v, np.arange(len(v)).reshape(-1, 3))


def test_closest_of_several_and_any_hit():
    near, far = TRI, TRI + [0.0, 0.0, -1.0]
    rays = RayBatch(np.array([[0.25, 0.25, 1.0]]), np.array([DOWN]), 0.0, np.inf)
    for order, expected_prim in (((near, far), 0), ((far, near), 1)):
        mesh = _stack(*order)
        h, rob = intersect(mesh, rays, robustness=True)
        assert h.prim_id[0] == expected_prim and abs(h.t[0] - 1.0) <= REL_T * mesh.diagonal()
        assert abs(rob.second_t[0] - 2.0) <= REL_T * mesh.diagonal()
        assert rob.gap(h)[0] == pytest.approx(1.0, abs=1e-12)
        assert not rob.non_robust(h, mesh.diagonal())[0]
        a = intersect(mesh, rays, query="any")
        assert a.hit[0] and a.prim_id[0] == 0  # any-hit: lowest valid primitive index


def test_shared_edge_tie_and_robustness_flags():
    # Two triangles sharing the edge x + y = 1 (square split along the diagonal).
    sq = TriangleMesh(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
        [[0, 1, 2], [1, 3, 2]],
    )
    rays = RayBatch(
        np.array([[0.5, 0.5, 1.0], [0.2, 0.2, 1.0]]), np.array([DOWN, DOWN]), 0.0, np.inf
    )
    h, rob = intersect(sq, rays, robustness=True)
    assert h.prim_id.tolist() == [0, 0]  # tie at the shared edge -> lowest index
    assert rob.second_t[0] == h.t[0] == 1.0  # both triangles hit at t = 1: gap 0
    assert rob.edge_margin[0] == 0.0 and rob.edge_margin[1] == pytest.approx(0.2)
    assert rob.non_robust(h, sq.diagonal()).tolist() == [True, False]


def test_geom_ids_from_scene():
    scene = Scene.from_meshes([TriangleMesh(TRI + [5, 0, 0], [[0, 1, 2]]), MESH])
    rays = RayBatch(
        np.array([[0.25, 0.25, 1.0], [5.25, 0.25, 1.0]]), np.array([DOWN, DOWN]), 0.0, np.inf
    )
    h = intersect(scene, rays)
    assert h.prim_id.tolist() == [1, 0] and h.geom_id.tolist() == [1, 0]


@pytest.mark.parametrize("scale, offset", [(1.0, 0.0), (1e3, 0.0), (1e-3, 0.0), (1.0, 1e3)])
def test_scaled_and_translated(scale, offset):
    """Hand case 'interior_oblique' under exact (power-of-ten) scaling and translation."""
    mesh = TriangleMesh(TRI * scale + offset, [[0, 1, 2]])
    o = (np.array([0.25 - 2 / 3, 0.25 - 4 / 3, 4 / 3]) * scale) + offset
    rays = RayBatch(o[None], np.array([[1 / 3, 2 / 3, -2 / 3]]), 0.0, np.inf)
    h = intersect(mesh, rays)
    assert h.hit[0] and abs(h.t[0] - 2.0 * scale) <= REL_T * mesh.diagonal()


def test_random_property_known_targets():
    """Rays aimed at known interior points of random well-shaped triangles."""
    rng = np.random.Generator(np.random.PCG64(2026))
    n = 2000
    v = rng.uniform(-10, 10, (n, 3, 3))
    e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    nrm = np.cross(e1, e2)
    lmax = np.max(np.linalg.norm(np.stack([e1, e2, v[:, 2] - v[:, 1]]), axis=2), axis=0)
    good = np.linalg.norm(nrm, axis=1) / lmax**2 > 0.1  # shape quality bound
    v, nrm = v[good], nrm[good]
    m = len(v)
    uv = rng.uniform(0.01, 0.49, (m, 2))  # margin >= 0.01 from every edge
    p = (1 - uv.sum(1))[:, None] * v[:, 0] + uv[:, 0:1] * v[:, 1] + uv[:, 1:2] * v[:, 2]
    d = rng.normal(size=(m, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    cos = np.abs(np.einsum("ij,ij->i", d, nrm / np.linalg.norm(nrm, axis=1, keepdims=True)))
    keep = cos > 0.1  # incidence bound
    v, uv, p, d = v[keep], uv[keep], p[keep], d[keep]
    t_true = rng.uniform(1.0, 20.0, len(v))
    origins = p - t_true[:, None] * d
    assert len(v) > 300
    for k in range(len(v)):  # one single-triangle scene per ray; D includes the ray origin
        mesh = TriangleMesh(v[k], [[0, 1, 2]])
        h = intersect(mesh, RayBatch(origins[k : k + 1], d[k : k + 1], 0.0, np.inf))
        dscale = np.linalg.norm(np.ptp(np.vstack([v[k], origins[k : k + 1]]), axis=0))
        assert h.hit[0]
        assert abs(h.t[0] - t_true[k]) <= REL_T * dscale
        assert abs(h.u[0] - uv[k, 0]) <= 1e-10 and abs(h.v[0] - uv[k, 1]) <= 1e-10


def test_chunking_invariance():
    from rftrace.rays import incoherent
    from rftrace.scene import soup

    scene = soup(300, 4, extent=10.0)
    rays = incoherent(scene.aabb(), 400, 5)
    ref, rref = intersect(scene, rays, robustness=True)
    for budget in (7 * 192, 1000 * 192, 10**9):  # uneven chunk boundaries, then a single chunk
        h, r = intersect(scene, rays, memory_budget_bytes=budget, robustness=True)
        for name in ("t", "prim_id", "geom_id", "u", "v"):
            np.testing.assert_array_equal(getattr(h, name), getattr(ref, name))
        np.testing.assert_array_equal(r.second_t, rref.second_t)
        a = intersect(scene, rays, query="any", memory_budget_bytes=budget)
        np.testing.assert_array_equal(a.hit, ref.hit)
