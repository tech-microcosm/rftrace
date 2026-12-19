import numpy as np
import pytest

from rftrace.rays import (
    HitBatch,
    RayBatch,
    coherent,
    fibonacci_directions,
    incoherent,
    point_source,
)

UNIT_TOL = 1e-15  # ≈ 4.5 ulp(1); FP64 normalization error is ≤ ~2 ulp


def _unit_ok(rays: RayBatch) -> None:
    assert np.max(np.abs(np.linalg.norm(rays.directions, axis=1) - 1.0)) <= UNIT_TOL


def test_coherent_grid():
    eye, target = np.array([0.0, -10.0, 2.0]), np.array([0.0, 0.0, 2.0])
    r = coherent(eye, target, 33, 21, fov_y_deg=60.0)
    assert len(r) == 33 * 21
    _unit_ok(r)
    np.testing.assert_array_equal(r.origins, np.broadcast_to(eye, (len(r), 3)))
    centre = r.directions[10 * 33 + 16]  # odd sizes: the centre pixel looks straight ahead
    np.testing.assert_allclose(centre, [0.0, 1.0, 0.0], atol=1e-15)
    assert r.directions[0, 2] > 0 and r.directions[-1, 2] < 0  # row 0 is the top row
    assert r.directions[0, 0] < 0 and r.directions[32, 0] > 0  # columns left -> right
    half = np.degrees(np.arcsin(r.directions[16, 2]))  # top-centre pixel elevation
    assert half == pytest.approx(
        np.degrees(np.arctan(np.tan(np.radians(30)) * (1 - 1 / 21))), rel=1e-12
    )
    with pytest.raises(ValueError):
        coherent(eye, eye + [0, 0, 1], 4, 4)  # up parallel to view


@pytest.mark.parametrize("n", [1, 2, 10, 1001, 100000])
def test_point_source_fibonacci(n):
    origin = np.array([1.0, 2.0, 3.0])
    r = point_source(origin, n)
    assert len(r) == n
    _unit_ok(r)
    np.testing.assert_array_equal(r.origins[-1], origin)
    mean = r.directions.mean(axis=0)
    # z_i is symmetric about 0; x, y partial sums of r_i·cos/sin(i·ga) are bounded by
    # (max r + TV(r)) / |sin(ga/2)| ≈ 3.2, hence |mean| ≤ 4/n.
    assert abs(mean[2]) <= 1e-15 * n**0.5 + 1e-16
    assert np.all(np.abs(mean[:2]) <= 4.0 / n)
    if n >= 1000:  # quasi-uniform: hemisphere counts balance to O(1)
        assert abs(np.sum(r.directions[:, 0] > 0) - n / 2) <= 0.01 * n


def test_fibonacci_deterministic():
    np.testing.assert_array_equal(fibonacci_directions(500), fibonacci_directions(500))


def test_incoherent():
    box = np.array([[-1.0, 2.0, 0.0], [3.0, 5.0, 10.0]])
    n = 20000
    a, b, c = incoherent(box, n, 1), incoherent(box, n, 1), incoherent(box, n, 2)
    assert len(a) == n
    _unit_ok(a)
    assert a.checksums() == b.checksums() and a.checksums()["rays"] != c.checksums()["rays"]
    assert np.all(a.origins >= box[0]) and np.all(a.origins <= box[1])
    # uniform directions: each component has variance 1/3; 5-sigma bound on the sample mean
    assert np.all(np.abs(a.directions.mean(axis=0)) <= 5 * np.sqrt(1 / (3 * n)))


def test_raybatch_validation_and_create():
    with pytest.raises(ValueError):
        RayBatch(np.zeros((2, 3)), np.array([[2.0, 0, 0], [1.0, 0, 0]]), 0.0, np.inf)
    with pytest.raises(ValueError):
        RayBatch.create(np.zeros(3), [[1.0, 0, 0]], tmin=-1.0)
    with pytest.raises(ValueError):
        RayBatch.create(np.zeros(3), [[1.0, 0, 0]], tmin=2.0, tmax=1.0)
    with pytest.raises(ValueError):
        RayBatch.create(np.zeros(3), [[0.0, 0, 0]])
    with pytest.raises(ValueError):
        RayBatch.create([np.nan, 0, 0], [[1.0, 0, 0]])
    r = RayBatch.create([0.0, 0.0, 0.0], [[3.0, 4.0, 0.0], [0.0, 0.0, -2.0]], tmax=[5.0, np.inf])
    np.testing.assert_array_equal(r.directions, [[0.6, 0.8, 0.0], [0.0, 0.0, -1.0]])
    assert r.tmax.tolist() == [5.0, np.inf] and r.tmin.tolist() == [0.0, 0.0]
    f32 = r.backend_arrays()
    assert all(a.dtype == np.float32 and a.flags.c_contiguous for a in f32.values())


def test_hitbatch_contract():
    h = HitBatch.misses(3)
    assert h.t.tolist() == [np.inf] * 3 and h.prim_id.tolist() == [-1] * 3
    assert not h.hit.any() and np.isnan(h.u).all()
    with pytest.raises(ValueError):
        HitBatch([1.0], [-1], [-1], [0.0], [0.0])  # finite t on a miss
    with pytest.raises(ValueError):
        HitBatch([np.inf], [0], [0], [0.0], [0.0])  # infinite t on a hit
