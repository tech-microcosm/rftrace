"""Unit tests for the Vulkan ray-tracing backend (M5)."""

import numpy as np
import pytest

from rftrace.backends import VulkanBackend
from rftrace.rays import incoherent, point_source
from rftrace.reference import intersect
from rftrace.scene import boxes, city, soup, spheres

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def small_scenes():
    return {
        "city": city(300, 1),
        "boxes": boxes(100, 1),
        "spheres": spheres(80, 1),
        "soup": soup(200, 1),
    }


@pytest.mark.parametrize("mode", ["ray_query", "ray_tracing_pipeline"])
@pytest.mark.parametrize("name", ["city", "boxes", "spheres", "soup"])
def test_closest_hit_matches_reference(mode, name, small_scenes):
    s = small_scenes[name]
    r = point_source(np.array([0.0, 0.0, 3.0]), 64, tmin=1e-4)
    rh, _ = intersect(s, r, robustness=True)
    be = VulkanBackend(mode=mode)
    be.build(s)
    h, q = be.closest_hit(r)
    assert q.num_hits == int(rh.hit.sum())
    assert np.array_equal(h.prim_id, rh.prim_id)
    assert np.array_equal(h.geom_id, rh.geom_id)


@pytest.mark.parametrize("mode", ["ray_query", "ray_tracing_pipeline"])
def test_any_hit_matches_reference(mode, small_scenes):
    s = small_scenes["city"]
    r = incoherent(s.aabb(), 128, 7)
    rh, _ = intersect(s, r, robustness=True)
    be = VulkanBackend(mode=mode)
    be.build(s)
    occ, q = be.any_hit(r)
    assert np.array_equal(occ, rh.hit)
    assert q.num_hits == int(rh.hit.sum())


def test_deterministic(mode="ray_query"):
    s = city(300, 1)
    r = incoherent(s.aabb(), 128, 3)
    be = VulkanBackend(mode=mode)
    be.build(s)
    h1, _ = be.closest_hit(r)
    h2, _ = be.closest_hit(r)
    assert np.array_equal(h1.t, h2.t)
    assert np.array_equal(h1.prim_id, h2.prim_id)


def test_capabilities():
    be = VulkanBackend()
    c = be.capabilities()
    assert c.backend_name == "vulkan"
    assert c.two_sided
    assert c.supports_closest_hit and c.supports_any_hit
    assert c.precision == "fp32"


def test_empty_ray_batch(small_scenes):
    from rftrace.rays.batch import RayBatch

    s = small_scenes["city"]
    be = VulkanBackend()
    be.build(s)
    r = RayBatch(np.empty((0, 3)), np.empty((0, 3)), np.empty(0), np.empty(0))
    h, q = be.closest_hit(r)
    assert q.num_rays == 0 and q.num_hits == 0


def test_get_backend_registration():
    from rftrace.backends import get_backend

    be = get_backend("vulkan", mode="ray_query")
    assert isinstance(be, VulkanBackend)
    assert be.config["mode"] == "ray_query"
