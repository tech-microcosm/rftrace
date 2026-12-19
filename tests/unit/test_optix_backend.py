"""Unit tests for the NVIDIA OptiX 9.1 GPU backend (src/rftrace/backends/optix.py)."""

import numpy as np
import pytest

from rftrace.backends import BackendRayArrays, OptiXBackend, get_backend
from rftrace.bench import run_gb1
from rftrace.bench.config import GB1Config, WorkloadGroup
from rftrace.rays import RayBatch, coherent, incoherent
from rftrace.scene import Scene, TriangleMesh, boxes, city

pytestmark = pytest.mark.gpu


def test_capabilities_and_factory():
    with get_backend("optix", build_preference="fast_trace", compact=True) as be:
        cap = be.capabilities()
        assert cap.backend_name == "optix"
        assert cap.backend_version == "9.1.0"
        assert cap.device_type == "gpu"
        assert cap.precision == "fp32"
        assert cap.two_sided is True
        assert cap.watertight is True
        assert cap.supports_closest_hit and cap.supports_any_hit
        assert cap.supports_packet_rays is False
        assert "rtcore_v=" in cap.detail and "abi=118" in cap.detail


def test_build_stats_compaction_and_lifecycle():
    s = boxes(1200, 1)
    with OptiXBackend(compact=False) as be_raw, OptiXBackend(compact=True) as be_cmp:
        assert not be_cmp.has_scene
        with pytest.raises(RuntimeError):
            be_cmp.closest_hit(RayBatch.create([0, 0, 0], [[1, 0, 0]]))

        bs_raw = be_raw.build(s)
        bs_cmp = be_cmp.build(s)
        assert be_cmp.has_scene
        assert bs_cmp.num_triangles == s.n_triangles
        assert bs_cmp.num_vertices == s.mesh.n_vertices
        assert bs_cmp.build_time_s > 0.0 and bs_cmp.upload_time_s >= 0.0
        assert bs_cmp.device_init_time_s > 0.0
        assert bs_cmp.accel_bytes > 0 and bs_cmp.peak_build_bytes >= bs_cmp.accel_bytes
        assert bs_cmp.accel_bytes <= bs_raw.accel_bytes
        assert bs_cmp.timing_method == "cudaEventElapsedTime"

        be_cmp.clear()
        assert not be_cmp.has_scene
        assert be_cmp.resident_device_bytes() == 0


def test_two_sided_geom_ids_and_interval():
    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    scene = Scene.from_meshes(
        [TriangleMesh(tri, [[0, 1, 2]]), TriangleMesh(tri + [5, 0, 0], [[0, 1, 2]])]
    )
    rays = RayBatch(
        origins=np.array(
            [
                [0.25, 0.25, 1.0],  # front face geom 0, t = 1
                [0.25, 0.25, -1.0],  # back face geom 0, t = 1 (two-sided)
                [5.25, 0.25, 2.0],  # geom 1, t = 2
                [0.25, 0.25, 1.0],  # tmax clips hit
                [0.25, 0.25, 1.0],  # tmin skips hit
                [2.0, 2.0, 1.0],  # miss
            ]
        ),
        directions=np.array(
            [
                [0.0, 0.0, -1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
            ]
        ),
        tmin=np.array([0.0, 0.0, 0.0, 0.0, 1.5, 0.0]),
        tmax=np.array([np.inf, np.inf, np.inf, 0.5, np.inf, np.inf]),
    )
    with OptiXBackend() as be:
        be.build(scene)
        hits, qs = be.closest_hit(rays)
        occ, qa = be.any_hit(rays)

    assert qs.num_rays == 6 and qs.num_hits == 3 and qa.num_hits == 3
    assert qs.h2d_time_s > 0.0 and qs.d2h_time_s > 0.0 and qs.device_peak_bytes > 0
    assert hits.hit.tolist() == [True, True, True, False, False, False]
    assert occ.tolist() == hits.hit.tolist()
    assert hits.prim_id.tolist() == [0, 0, 1, -1, -1, -1]
    assert hits.geom_id.tolist() == [0, 0, 1, -1, -1, -1]
    np.testing.assert_allclose(hits.t[:3], [1.0, 1.0, 2.0], atol=1e-6)
    np.testing.assert_allclose(hits.u[:3], [0.25, 0.25, 0.25], atol=1e-6)
    np.testing.assert_allclose(hits.v[:3], [0.25, 0.25, 0.25], atol=1e-6)
    assert np.all(np.isinf(hits.t[3:])) and np.all(np.isnan(hits.u[3:]))


@pytest.mark.parametrize("n_rays", [0, 1, 7, 13, 1003])
def test_empty_and_odd_ray_counts_and_batching(n_rays):
    scene = city(600, 4)
    rays = (
        RayBatch(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0))
        if n_rays == 0
        else incoherent(scene.aabb(), n_rays, 9)
    )
    rb = BackendRayArrays.from_ray_batch(rays)

    with (
        OptiXBackend(max_rays_per_launch=10_000) as b_one,
        OptiXBackend(max_rays_per_launch=137) as b_batched,
    ):
        b_one.build(scene)
        b_batched.build(scene)
        h1, q1 = b_one.closest_hit(rb)
        hb, qb = b_batched.closest_hit(rb, memory_budget_bytes=4096)
        a1, _ = b_one.any_hit(rb)
        ab, qab = b_batched.any_hit(rb, memory_budget_bytes=2048)

    assert q1.num_rays == n_rays and qb.num_rays == n_rays
    if n_rays > 137:
        assert qb.batches > 1 and qab.batches > 1
    np.testing.assert_array_equal(h1.prim_id, hb.prim_id)
    np.testing.assert_array_equal(h1.geom_id, hb.geom_id)
    np.testing.assert_array_equal(h1.t, hb.t)
    np.testing.assert_array_equal(a1, ab)
    np.testing.assert_array_equal(a1, h1.hit)


def test_determinism_and_config_validation():
    scene = boxes(1200, 2)
    lo, hi = scene.aabb()
    eye = np.array([lo[0] - 20.0, 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])])
    rays = coherent(eye, 0.5 * (lo + hi), 40, 30)
    with OptiXBackend() as be:
        be.build(scene)
        h_a, _ = be.closest_hit(rays)
        h_b, _ = be.closest_hit(rays)
        np.testing.assert_array_equal(h_a.prim_id, h_b.prim_id)
        np.testing.assert_array_equal(h_a.t, h_b.t)

    with pytest.raises(ValueError):
        OptiXBackend(build_preference="invalid")
    with pytest.raises(ValueError):
        OptiXBackend(max_rays_per_launch=0)
    with pytest.raises(RuntimeError):
        with OptiXBackend(max_vram_bytes=1024) as be:
            be.build(boxes(1200, 1))


def test_gb1_runner_with_optix(tmp_path):
    out_file = tmp_path / "gb1_optix_test.json"
    cfg = GB1Config(
        benchmark="GB-1",
        description="optix unit integration",
        backend="optix",
        backend_options={"compact": True, "max_rays_per_launch": 250},
        scene_seed=1,
        ray_seed=2,
        warmup_runs=1,
        measured_runs=3,
        ray_budget_bytes=16_000,
        max_host_memory_bytes=100_000_000,
        accuracy_max_triangles=1000,
        accuracy_max_rays=1000,
        capture_probes=False,
        groups=(
            WorkloadGroup(
                name="tiny_gpu",
                scene_types=("boxes",),
                triangle_counts=(120,),
                ray_types=("coherent",),
                ray_counts=(500,),
                queries=("closest", "any"),
                check_accuracy=True,
            ),
        ),
    )
    payload = run_gb1(cfg, output_path=out_file, verbose=False)
    s = payload["summary"]
    assert s["completed"] == 2 and s["skipped"] == 0
    assert s["all_deterministic"] is True
    assert s["accuracy_all_passed"] is True
    for r in payload["results"]:
        assert r["memory"]["device_peak_bytes"] > 0
        assert r["h2d_s"] is not None and r["d2h_s"] is not None
        assert r["batches"] >= 2
