"""Unit + V-G-05/V-G-07 tests for the custom CUDA BVH traversal backend (M4)."""

import numpy as np
import pytest

from rftrace.backends import BackendRayArrays, CudaBackend, EmbreeBackend, OptiXBackend, get_backend
from rftrace.bench.accuracy import GB1_A1_T_REL_TOL, compare_to_reference
from rftrace.rays import RayBatch, incoherent
from rftrace.reference import intersect
from rftrace.scene import Scene, TriangleMesh, boxes, city
from rftrace.scene.synthetic import _unit_box_template

pytestmark = pytest.mark.gpu

SOURCES = ("embree", "lbvh")
SCHEDULERS = ("per_ray",)  # wavefront has a known concurrency bug (see test_wavefront_known_issue)


def test_capabilities_and_factory():
    for src in SOURCES:
        with get_backend("cuda", bvh_source=src, scheduler="per_ray") as be:
            cap = be.capabilities()
            assert cap.backend_name == "cuda"
            assert cap.device_type == "gpu"
            assert cap.precision == "fp32"
            assert cap.two_sided is True
            assert cap.watertight is False  # Möller-Trumbore is not watertight on shared edges
            assert cap.supports_closest_hit and cap.supports_any_hit
            assert f"bvh={src}" in cap.detail
    with pytest.raises(ValueError):
        CudaBackend(bvh_source="invalid")
    with pytest.raises(ValueError):
        CudaBackend(scheduler="invalid")


@pytest.mark.parametrize("src", SOURCES)
def test_build_stats_and_lifecycle(src):
    s = boxes(1200, 1)
    with CudaBackend(bvh_source=src) as be:
        assert not be.has_scene
        with pytest.raises(RuntimeError):
            be.closest_hit(RayBatch.create([0, 0, 0], [[1, 0, 0]]))
        bs = be.build(s)
        assert be.has_scene
        assert bs.num_triangles == s.n_triangles
        assert bs.accel_bytes > 0 and bs.peak_build_bytes == 0  # peak only tracked for GAS builders
        assert bs.device_init_time_s >= 0.0
        be.clear()
        assert not be.has_scene


@pytest.mark.parametrize("src", SOURCES)
@pytest.mark.parametrize("sch", SCHEDULERS)
def test_closest_and_any_vs_fp64_reference(src, sch):
    scene = city(600, seed=4)
    rays = incoherent(scene.aabb(), 2000, seed=9)
    rb = BackendRayArrays.from_ray_batch(rays)
    ref_hits, ref_rob = intersect(scene, rays, query="closest", robustness=True)

    with CudaBackend(bvh_source=src, scheduler=sch) as be:
        be.build(scene)
        hits, qs = be.closest_hit(rb)
        occ, qa = be.any_hit(rb)

    assert qs.num_hits == qa.num_hits
    assert np.array_equal(occ, hits.hit)  # any-hit mask == closest-hit mask
    assert ref_hits.hit.sum() > 0  # scene must have hits for a meaningful test
    report = compare_to_reference(
        scene, rays, ref_hits, ref_rob, hits, occ, t_rel_tol=GB1_A1_T_REL_TOL
    )
    assert report.passed_a1, f"{src}/{sch}: {report}"
    # any-hit determinism
    assert np.array_equal(occ, hits.hit)


@pytest.mark.parametrize("src", SOURCES)
@pytest.mark.parametrize("sch", SCHEDULERS)
def test_cross_backend_agreement(src, sch):
    """V-G-05: custom CUDA vs Embree & OptiX on identical FP32 inputs."""
    scene = boxes(1200, seed=42)
    rays = incoherent(scene.aabb(), 1500, seed=100)
    rb = BackendRayArrays.from_ray_batch(rays)
    ref_hits, ref_rob = intersect(scene, rays, query="closest", robustness=True)
    with (
        EmbreeBackend(robust=True) as emb,
        OptiXBackend() as opt,
        CudaBackend(bvh_source=src, scheduler=sch) as cu,
    ):
        emb.build(scene)
        opt.build(scene)
        cu.build(scene)
        eh, _ = emb.closest_hit(rb)
        oh, _ = opt.closest_hit(rb)
        ch, _ = cu.closest_hit(rb)

    rob = ~ref_rob.non_robust(ref_hits, scene.diagonal())
    assert np.array_equal(ch.hit[rob], eh.hit[rob])
    assert np.array_equal(ch.prim_id[rob], eh.prim_id[rob])
    assert np.array_equal(ch.prim_id[rob], oh.prim_id[rob])


@pytest.mark.parametrize("src", SOURCES)
def test_geom_ids_and_interval(src):
    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    scene = Scene.from_meshes(
        [TriangleMesh(tri, [[0, 1, 2]]), TriangleMesh(tri + [5, 0, 0], [[0, 1, 2]])]
    )
    rays = RayBatch(
        origins=np.array(
            [[0.25, 0.25, 1.0], [0.25, 0.25, -1.0], [5.25, 0.25, 2.0], [2.0, 2.0, 1.0]]
        ),
        directions=np.array([[0, 0, -1.0], [0, 0, 1.0], [0, 0, -1.0], [0, 0, -1.0]]),
        tmin=0.0,
        tmax=np.inf,
    )
    with CudaBackend(bvh_source=src, scheduler="per_ray") as be:
        be.build(scene)
        hits, _ = be.closest_hit(rays)
        occ, _ = be.any_hit(rays)
    assert hits.hit.tolist() == [True, True, True, False]
    assert hits.prim_id.tolist() == [0, 0, 1, -1]
    assert hits.geom_id.tolist() == [0, 0, 1, -1]
    np.testing.assert_allclose(hits.t[:3], [1.0, 1.0, 2.0], atol=1e-6)
    assert occ.tolist() == hits.hit.tolist()


@pytest.mark.parametrize("src", SOURCES)
def test_determinism(src):
    scene = city(600, 4)
    rays = incoherent(scene.aabb(), 1000, 5)
    with CudaBackend(bvh_source=src, scheduler="per_ray") as be:
        be.build(scene)
        a, _ = be.closest_hit(rays)
        b, _ = be.closest_hit(rays)
    np.testing.assert_array_equal(a.prim_id, b.prim_id)
    np.testing.assert_array_equal(a.t, b.t)


def test_vg07_watertightness_reported_not_gated():
    """Custom CUDA is Möller-Trumbore (not watertight); V-G-07 leak count is reported."""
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
    rays = RayBatch.create(np.zeros((len(targets), 3)), targets)
    for src in SOURCES:
        with CudaBackend(bvh_source=src, scheduler="per_ray") as be:
            be.build(Scene.from_meshes([box]))
            hits, _ = be.closest_hit(rays)
            # report only (no gate): Möller-Trumbore is not watertight on shared edges.
            assert 0.0 < hits.hit.mean() < 1.0  # some leak, some hit


@pytest.mark.xfail(
    reason="wavefront global work queue drops hits under concurrent updates (documented)"
)
@pytest.mark.parametrize("src", SOURCES)
def test_wavefront_known_issue(src):
    scene = city(600, seed=4)
    rays = incoherent(scene.aabb(), 2000, seed=9)
    rb = BackendRayArrays.from_ray_batch(rays)
    ref_hits, _ = intersect(scene, rays, query="closest", robustness=True)
    with CudaBackend(bvh_source=src, scheduler="wavefront") as be:
        be.build(scene)
        hits, _ = be.closest_hit(rb)
    assert hits.hit.sum() == ref_hits.hit.sum()


def test_gb1_runner_integration(tmp_path):
    from rftrace.bench import run_gb1
    from rftrace.bench.config import GB1Config, WorkloadGroup

    cfg = GB1Config(
        benchmark="GB-1",
        description="cuda unit",
        backend="cuda",
        backend_options={
            "bvh_source": "embree",
            "scheduler": "per_ray",
            "max_rays_per_launch": 200,
        },
        scene_seed=1,
        ray_seed=2,
        warmup_runs=1,
        measured_runs=3,
        ray_budget_bytes=8192,
        max_host_memory_bytes=100_000_000,
        accuracy_max_triangles=1000,
        accuracy_max_rays=1000,
        capture_probes=False,
        groups=(
            WorkloadGroup(
                name="g",
                scene_types=("city",),
                triangle_counts=(120,),
                ray_types=("coherent",),
                ray_counts=(400,),
                queries=("closest", "any"),
                check_accuracy=True,
            ),
        ),
    )
    payload = run_gb1(cfg, output_path=tmp_path / "gb1_cuda.json", verbose=False)
    s = payload["summary"]
    assert s["completed"] == 2 and s["all_deterministic"] is True
    assert s["accuracy_all_passed"] is True
