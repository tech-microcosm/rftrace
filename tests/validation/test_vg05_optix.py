"""V-G-05 & V-G-07 — OptiX 9.1 GPU backend vs Embree CPU & FP64 reference.

Acceptance (docs/validation-plan.md §2, benchmarks/README.md GB-1 A1 — defined before running):
On robust rays (reference hit barycentric margin >= 1e-4 and gap to second hit >= 1e-4 * D):
  - 100% hit/miss agreement (closest-hit and any-hit) vs FP64 reference and Embree
  - 100% prim_id and geom_id agreement
  - |t - t_ref| <= 1e-5 * D
Non-robust disagreement rates are reported, never hidden.
V-G-07: leak count = 0 for rays from inside closed meshes through shared edges/vertices.
"""

import numpy as np
import pytest

from rftrace.backends import BackendRayArrays, EmbreeBackend, OptiXBackend
from rftrace.bench.accuracy import GB1_A1_T_REL_TOL, compare_to_reference
from rftrace.rays import RayBatch, coherent, incoherent, point_source
from rftrace.reference import intersect
from rftrace.scene import GENERATORS, Scene, TriangleMesh, boxes, spheres
from rftrace.scene.synthetic import _unit_box_template

pytestmark = pytest.mark.gpu

SCENE_TYPES = ("boxes", "city", "spheres", "soup")
RAY_TYPES = ("coherent", "point_source", "incoherent")


def _make_rays(scene: Scene, ray_type: str, n_rays: int, seed: int) -> RayBatch:
    lo, hi = scene.aabb()
    center = 0.5 * (lo + hi)
    diag = scene.diagonal()
    if ray_type == "coherent":
        side = int(np.sqrt(n_rays))
        eye = center + np.array([-0.6 * diag, -0.3 * diag, 0.25 * diag])
        return coherent(eye, center, side, side, fov_y_deg=60.0)
    if ray_type == "point_source":
        origin = np.array([center[0], center[1], lo[2] + 0.35 * (hi[2] - lo[2])])
        return point_source(origin, n_rays)
    if ray_type == "incoherent":
        return incoherent(scene.aabb(), n_rays, seed)
    raise ValueError(ray_type)


@pytest.mark.parametrize("scene_type", SCENE_TYPES)
@pytest.mark.parametrize("ray_type", RAY_TYPES)
def test_vg05_optix_vs_fp64_and_embree(scene_type, ray_type):
    scene = GENERATORS[scene_type](1000, seed=42)
    rays = _make_rays(scene, ray_type, n_rays=2500, seed=100)
    rb = BackendRayArrays.from_ray_batch(rays)
    geom = scene.backend_arrays()

    ref_hits, ref_rob = intersect(scene, rays, query="closest", robustness=True)
    with EmbreeBackend(robust=True) as emb, OptiXBackend(compact=True) as opt:
        emb.build(geom)
        opt.build(geom)
        emb_hits, _ = emb.closest_hit(rb)
        opt_hits, _ = opt.closest_hit(rb)
        opt_occ, _ = opt.any_hit(rb)

    rep_ref = compare_to_reference(
        scene, rays, ref_hits, ref_rob, opt_hits, opt_occ, t_rel_tol=GB1_A1_T_REL_TOL
    )
    assert rep_ref.n_ref_hits > 0
    assert rep_ref.passed_a1, f"{scene_type}/{ray_type} vs FP64: {rep_ref}"

    # Cross-check OptiX vs Embree on identical FP32 inputs over robust rays
    non_rob = ref_rob.non_robust(ref_hits, scene.diagonal())
    rob = ~non_rob
    assert np.array_equal(opt_hits.hit[rob], emb_hits.hit[rob])
    assert np.array_equal(opt_hits.prim_id[rob], emb_hits.prim_id[rob])
    assert np.array_equal(opt_hits.geom_id[rob], emb_hits.geom_id[rob])
    both_rob = rob & opt_hits.hit & emb_hits.hit
    if np.any(both_rob):
        max_be_diff = float(np.max(np.abs(opt_hits.t[both_rob] - emb_hits.t[both_rob])))
        assert max_be_diff <= GB1_A1_T_REL_TOL * scene.diagonal()


def test_vg05_optix_10k_triangles():
    """Larger V-G-05 check at the upper GB-1 small-scene size (N = 1e4, R = 1e4)."""
    scene = boxes(10_000, seed=7)
    rays = incoherent(scene.aabb(), 10_000, seed=8)
    rb = BackendRayArrays.from_ray_batch(rays)
    geom = scene.backend_arrays()

    ref_hits, ref_rob = intersect(scene, rays, query="closest", robustness=True)
    with EmbreeBackend(robust=True) as emb, OptiXBackend(compact=True) as opt:
        emb.build(geom)
        opt.build(geom)
        emb_hits, _ = emb.closest_hit(rb)
        opt_hits, _ = opt.closest_hit(rb)
        opt_occ, _ = opt.any_hit(rb)

    report = compare_to_reference(scene, rays, ref_hits, ref_rob, opt_hits, opt_occ)
    assert report.passed_a1, str(report)
    rob = ~ref_rob.non_robust(ref_hits, scene.diagonal())
    assert np.array_equal(opt_hits.prim_id[rob], emb_hits.prim_id[rob])


def test_vg07_optix_watertightness_closed_meshes():
    """V-G-07 for OptiX: rays from inside closed meshes through shared edges/vertices."""
    v, f = _unit_box_template(True)
    box = TriangleMesh(v * 10.0, f)
    corners = box.vertices
    edges = np.array(
        [
            0.5 * (box.vertices[a] + box.vertices[b])
            for tri in box.faces
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
        ]
    )
    targets = np.vstack([corners, edges])
    rays_fib = point_source([0.0, 0.0, 0.0], 1000)
    rays_targeted = RayBatch.create(np.zeros((len(targets), 3)), targets)

    with OptiXBackend(compact=True) as opt:
        opt.build(Scene.from_meshes([box]))
        h1, _ = opt.closest_hit(rays_fib)
        h2, _ = opt.closest_hit(rays_targeted)
        assert h1.hit.all(), f"OptiX leaked {(~h1.hit).sum()} Fibonacci rays inside closed box"
        assert h2.hit.all(), f"OptiX leaked {(~h2.hit).sum()} edge/corner rays inside closed box"

        sph = spheres(1280, seed=1, level=3, extent=0.0, radius_range=(5.0, 5.0))
        opt.build(sph)
        v_dirs = sph.mesh.vertices
        h_v, _ = opt.closest_hit(RayBatch.create(np.zeros((len(v_dirs), 3)), v_dirs))
        assert h_v.hit.all(), f"OptiX leaked {(~h_v.hit).sum()} vertex rays inside closed icosphere"
