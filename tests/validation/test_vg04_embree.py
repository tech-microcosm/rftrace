"""V-G-04 — Embree 4 CPU backend vs FP64 brute-force reference on GB-1 small scenes.

Acceptance (docs/validation-plan.md §2, benchmarks/README.md GB-1 A1 — defined before running):
On robust rays (reference hit barycentric margin >= 1e-4 and gap to second hit >= 1e-4 * D):
  - 100% hit/miss agreement (closest-hit and any-hit)
  - 100% prim_id and geom_id agreement
  - |t - t_ref| <= 1e-5 * D
Non-robust disagreement rate is reported, never hidden.
"""

import numpy as np
import pytest

from rftrace.backends import EmbreeBackend
from rftrace.bench.accuracy import GB1_A1_T_REL_TOL, compare_to_reference
from rftrace.rays import coherent, incoherent, point_source
from rftrace.reference import intersect
from rftrace.scene import GENERATORS, TriangleMesh, boxes, spheres
from rftrace.scene.synthetic import _unit_box_template

SCENE_TYPES = ("boxes", "city", "spheres", "soup")
RAY_TYPES = ("coherent", "point_source", "incoherent")


def _make_rays(scene, ray_type: str, n_rays: int, seed: int):
    lo, hi = scene.aabb()
    center = 0.5 * (lo + hi)
    diag = scene.diagonal()
    if ray_type == "coherent":
        side = int(np.sqrt(n_rays))
        eye = center + np.array([-0.6 * diag, -0.3 * diag, 0.25 * diag])
        return coherent(eye, center, side, side, fov_y_deg=60.0)
    if ray_type == "point_source":
        # Place Tx slightly above centre (for city, above street level)
        origin = np.array([center[0], center[1], lo[2] + 0.35 * (hi[2] - lo[2])])
        return point_source(origin, n_rays)
    if ray_type == "incoherent":
        return incoherent(scene.aabb(), n_rays, seed)
    raise ValueError(ray_type)


@pytest.mark.parametrize("scene_type", SCENE_TYPES)
@pytest.mark.parametrize("ray_type", RAY_TYPES)
def test_vg04_embree_vs_fp64_reference(scene_type, ray_type):
    scene = GENERATORS[scene_type](1000, seed=42)
    rays = _make_rays(scene, ray_type, n_rays=2500, seed=100)

    ref_hits, ref_rob = intersect(scene, rays, query="closest", robustness=True)
    with EmbreeBackend(robust=True, build_quality="medium", packet_size=1) as be:
        be.build(scene)
        emb_hits, _ = be.closest_hit(rays)
        emb_occ, _ = be.any_hit(rays)
        emb_hits_p8, _ = be.closest_hit(rays, packet_size=8, coherent_hint=(ray_type == "coherent"))

    report = compare_to_reference(
        scene, rays, ref_hits, ref_rob, emb_hits, emb_occ, t_rel_tol=GB1_A1_T_REL_TOL
    )
    report_p8 = compare_to_reference(
        scene, rays, ref_hits, ref_rob, emb_hits_p8, t_rel_tol=GB1_A1_T_REL_TOL
    )

    assert report.n_ref_hits > 0
    assert report.passed_a1, f"{scene_type}/{ray_type}: {report}"
    assert report_p8.passed_a1, f"{scene_type}/{ray_type} (packet8): {report_p8}"


def test_vg04_embree_10k_triangles():
    """Larger V-G-04 check at the upper GB-1 small-scene size (N = 1e4, R = 1e4)."""
    scene = boxes(10_000, seed=7)
    rays = incoherent(scene.aabb(), 10_000, seed=8)
    ref_hits, ref_rob = intersect(scene, rays, query="closest", robustness=True)
    with EmbreeBackend(robust=True) as be:
        be.build(scene)
        emb_hits, _ = be.closest_hit(rays)
        emb_occ, _ = be.any_hit(rays)
    report = compare_to_reference(scene, rays, ref_hits, ref_rob, emb_hits, emb_occ)
    assert report.passed_a1, str(report)


def test_vg07_embree_watertightness_closed_meshes():
    """V-G-07 precursor for Embree (robust=True): rays from inside closed meshes through shared
    edges and vertices must have 0 leaks."""
    v, f = _unit_box_template(True)
    box = TriangleMesh(v * 10.0, f)
    # Rays aimed directly at the 8 corners, 12 edge midpoints, and 1000 Fibonacci directions
    corners = box.vertices
    edges = np.array(
        [
            0.5 * (box.vertices[a] + box.vertices[b])
            for tri in box.faces
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
        ]
    )
    targets = np.vstack([corners, edges])
    rays_edges = point_source([0.0, 0.0, 0.0], 1000)
    rays_targeted = type(rays_edges).create(np.zeros((len(targets), 3)), targets)

    from rftrace.scene import Scene

    with EmbreeBackend(robust=True) as be:
        be.build(Scene.from_meshes([box]))
        h1, _ = be.closest_hit(rays_edges)
        h2, _ = be.closest_hit(rays_targeted)
        assert h1.hit.all(), f"leaked {(~h1.hit).sum()} Fibonacci rays inside closed box"
        assert h2.hit.all(), f"leaked {(~h2.hit).sum()} edge/corner rays inside closed box"

        # Single icosphere (level 3, 1280 triangles) from its centre through vertices & edges
        sph = spheres(1280, seed=1, level=3, extent=0.0, radius_range=(5.0, 5.0))
        be.build(sph)
        v_dirs = sph.mesh.vertices
        h_v, _ = be.closest_hit(type(rays_edges).create(np.zeros((len(v_dirs), 3)), v_dirs))
        assert h_v.hit.all(), f"leaked {(~h_v.hit).sum()} vertex rays inside closed icosphere"
