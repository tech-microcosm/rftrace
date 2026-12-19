"""Unit tests for the Embree 4 CPU backend (src/rftrace/backends/embree.py)."""

import numpy as np
import pytest

from rftrace.backends import BackendRayArrays, EmbreeBackend, get_backend
from rftrace.rays import RayBatch, coherent, incoherent
from rftrace.scene import Scene, TriangleMesh, boxes, city


def test_capabilities_and_factory():
    with get_backend("embree", robust=True, num_threads=2) as be:
        cap = be.capabilities()
        assert cap.backend_name == "embree"
        assert cap.backend_version == "4.4.1"
        assert cap.device_type == "cpu"
        assert cap.precision == "fp32"
        assert cap.two_sided is True
        assert cap.watertight is True
        assert cap.supports_closest_hit and cap.supports_any_hit
        assert cap.max_threads == 2
        assert "robust=1" in cap.detail

    with EmbreeBackend(robust=False) as be:
        assert be.capabilities().watertight is False

    with pytest.raises(ValueError):
        get_backend("unknown")


def test_build_stats_and_lifecycle():
    s = boxes(1200, 1)
    with EmbreeBackend() as be:
        assert not be.has_scene
        with pytest.raises(RuntimeError):
            be.closest_hit(RayBatch.create([0, 0, 0], [[1, 0, 0]]))
        bs = be.build(s)
        assert be.has_scene
        assert bs.num_triangles == s.n_triangles
        assert bs.num_vertices == s.mesh.n_vertices
        assert bs.build_time_s >= 0.0 and bs.upload_time_s >= 0.0 and bs.device_init_time_s >= 0.0
        assert bs.accel_bytes > 0 and bs.peak_build_bytes >= bs.accel_bytes
        assert bs.timing_method == "std::chrono::steady_clock"
        be.clear()
        assert not be.has_scene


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
    with EmbreeBackend() as be:
        be.build(scene)
        hits, qs = be.closest_hit(rays)
        occ, qa = be.any_hit(rays)

    assert qs.num_rays == 6 and qs.num_hits == 3 and qa.num_hits == 3
    assert hits.hit.tolist() == [True, True, True, False, False, False]
    assert occ.tolist() == hits.hit.tolist()
    assert hits.prim_id.tolist() == [0, 0, 1, -1, -1, -1]
    assert hits.geom_id.tolist() == [0, 0, 1, -1, -1, -1]
    np.testing.assert_allclose(hits.t[:3], [1.0, 1.0, 2.0], atol=1e-6)
    assert np.all(np.isinf(hits.t[3:])) and np.all(np.isnan(hits.u[3:]))


@pytest.mark.parametrize("n_rays", [0, 1, 7, 13, 1003])
def test_packet1_packet8_and_thread_agreement(n_rays):
    scene = city(600, 4)
    rays = (
        RayBatch(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0))
        if n_rays == 0
        else incoherent(scene.aabb(), n_rays, 9)
    )
    rb = BackendRayArrays.from_ray_batch(rays)

    with (
        EmbreeBackend(num_threads=1, packet_size=1) as b1,
        EmbreeBackend(num_threads=4, packet_size=8) as b8,
    ):
        b1.build(scene)
        b8.build(scene)
        h1, q1 = b1.closest_hit(rb)
        h8, q8 = b8.closest_hit(rb)
        h8_coh, _ = b8.closest_hit(rb, coherent_hint=True)
        a1, _ = b1.any_hit(rb)
        a8, _ = b8.any_hit(rb)

    assert q1.num_rays == n_rays and q8.num_rays == n_rays
    assert q1.num_hits == q8.num_hits
    np.testing.assert_array_equal(h1.prim_id, h8.prim_id)
    np.testing.assert_array_equal(h1.geom_id, h8.geom_id)
    np.testing.assert_array_equal(h1.t, h8.t)
    np.testing.assert_array_equal(h1.prim_id, h8_coh.prim_id)
    np.testing.assert_array_equal(a1, a8)
    np.testing.assert_array_equal(a1, h1.hit)


def test_determinism_and_memory_batching():
    scene = boxes(1200, 2)
    lo, hi = scene.aabb()
    eye = np.array([lo[0] - 20.0, 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])])
    rays = coherent(eye, 0.5 * (lo + hi), 40, 30)
    with EmbreeBackend(packet_size=8, coherent_hint=True) as be:
        be.build(scene)
        h_a, qa = be.closest_hit(rays)
        h_b, _ = be.closest_hit(rays)
        # Force multiple sub-batches via a tiny budget (~200 rays per batch)
        h_batched, qb = be.closest_hit(rays, memory_budget_bytes=12000)
        occ_a, _ = be.any_hit(rays)
        occ_batched, qob = be.any_hit(rays, memory_budget_bytes=8000)

    assert qa.batches == 1 and qb.batches > 1 and qob.batches > 1
    np.testing.assert_array_equal(h_a.prim_id, h_b.prim_id)
    np.testing.assert_array_equal(h_a.t, h_b.t)
    np.testing.assert_array_equal(h_a.prim_id, h_batched.prim_id)
    np.testing.assert_array_equal(h_a.t, h_batched.t)
    np.testing.assert_array_equal(occ_a, occ_batched)


def test_config_validation_and_memory_limit():
    with pytest.raises(ValueError):
        EmbreeBackend(build_quality="ultra")
    with pytest.raises(ValueError):
        EmbreeBackend(packet_size=4)
    with pytest.raises(RuntimeError):
        with EmbreeBackend(max_memory_bytes=1024) as be:
            be.build(boxes(1200, 1))
