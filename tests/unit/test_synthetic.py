import numpy as np
import pytest

from rftrace.scene import GENERATORS, TriangleMesh, boxes, city, soup, spheres
from rftrace.scene.synthetic import icosphere_template, random_rotations
from rftrace.util.rng import make_rng

TARGETS = [1, 100, 1000, 12345]


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_determinism(name):
    gen = GENERATORS[name]
    a, b, c = gen(2000, 7), gen(2000, 7), gen(2000, 8)
    assert a.checksums() == b.checksums()
    assert a.backend_arrays().checksums() == b.backend_arrays().checksums()
    assert a.checksums()["scene"] != c.checksums()["scene"]
    assert a.metadata == b.metadata and a.metadata["seed"] == 7


@pytest.mark.parametrize("target", TARGETS)
def test_exact_counts(target):
    b = boxes(target, 1)
    assert b.n_triangles == 12 * max(1, round(target / 12)) == b.metadata["triangles"]
    c = city(target, 1)
    assert c.n_triangles == 2 + 10 * max(1, round((target - 2) / 10)) == c.metadata["triangles"]
    for level in (0, 1, 2):
        s = spheres(target, 1, level=level)
        per = 20 * 4**level
        assert s.n_triangles == per * max(1, round(target / per)) == s.metadata["triangles"]
    assert soup(target, 1).n_triangles == target == soup(target, 1).metadata["triangles"]
    for scene in (b, c, s):
        assert scene.metadata["target_triangles"] == target


@pytest.mark.parametrize("bad", [0, -5, 1.5])
def test_invalid_arguments(bad):
    with pytest.raises(ValueError):
        boxes(bad, 1)
    with pytest.raises(ValueError):
        make_rng(-1 if bad == 0 else bad)  # type: ignore[arg-type]


def _component_check(mesh: TriangleMesh, verts_per_component: int) -> None:
    """Outward normals: each face normal points away from its component's vertex centroid."""
    comp = mesh.faces[:, 0] // verts_per_component
    centers = mesh.vertices.reshape(-1, verts_per_component, 3).mean(axis=1)
    v0, v1, v2 = mesh.triangle_vertices()
    outward = np.einsum("ij,ij->i", mesh.face_cross(), (v0 + v1 + v2) / 3 - centers[comp])
    assert np.all(outward > 0)
    # all three vertices of a face belong to the same component
    assert np.all(mesh.faces // verts_per_component == comp[:, None])


def test_boxes_closed_and_outward():
    s = boxes(1200, 3)
    assert s.mesh.is_closed_oriented()  # every edge shared by exactly 2 faces, opposite sense
    _component_check(s.mesh, 8)
    assert not s.mesh.degenerate_faces().any()
    assert s.geom_ids.tolist() == [0] * s.n_triangles


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_icosphere_template(level):
    v, f = icosphere_template(level)
    m = TriangleMesh(v, f)
    assert m.n_faces == 20 * 4**level
    assert m.n_vertices == 10 * 4**level + 2  # Euler: V − E + F = 2, E = 3F/2
    assert m.is_closed_oriented()
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, rtol=0, atol=1e-15)
    _component_check(m, m.n_vertices)


def test_spheres_closed_and_outward():
    s = spheres(3000, 5, level=1)
    assert s.mesh.is_closed_oriented()
    _component_check(s.mesh, 42)


def test_city_structure():
    s = city(500, 11)
    assert s.materials == ("ground", "building")
    ground = s.geom_ids == 0
    assert ground.sum() == 2 and s.geom_ids[~ground].tolist() == [1] * (s.n_triangles - 2)
    assert s.mesh.material_ids.tolist() == s.geom_ids.tolist()
    n = s.mesh.face_normals()
    np.testing.assert_array_equal(n[ground], [[0.0, 0.0, 1.0]] * 2)
    assert np.all(n[~ground][:, 2] >= 0)  # walls (0) and roofs (+1); no bottom faces
    _component_check(TriangleMesh(s.mesh.vertices[4:], s.mesh.faces[2:] - 4), 8)
    # buildings stand on the ground and do not overlap each other
    bv = s.mesh.vertices[4:].reshape(-1, 8, 3)
    lo, hi = bv.min(axis=1), bv.max(axis=1)
    assert np.all(lo[:, 2] == 0.0) and np.all(hi[:, 2] >= 10.0) and np.all(hi[:, 2] <= 60.0)
    overlap_x = (lo[:, None, 0] < hi[None, :, 0]) & (lo[None, :, 0] < hi[:, None, 0])
    overlap_y = (lo[:, None, 1] < hi[None, :, 1]) & (lo[None, :, 1] < hi[:, None, 1])
    overlap = overlap_x & overlap_y
    np.fill_diagonal(overlap, False)
    assert not overlap.any()
    glo, ghi = s.mesh.vertices[:4].min(axis=0), s.mesh.vertices[:4].max(axis=0)
    assert np.all(lo[:, :2] > glo[:2]) and np.all(hi[:, :2] < ghi[:2])


def test_soup_well_conditioned():
    s = soup(5000, 2)
    m = s.mesh
    assert m.n_vertices == 3 * m.n_faces and not m.is_closed_oriented()
    v0, v1, v2 = m.triangle_vertices()
    lmax2 = np.max([((v1 - v0) ** 2).sum(1), ((v2 - v1) ** 2).sum(1), ((v0 - v2) ** 2).sum(1)], 0)
    assert np.all(2 * m.face_areas() / lmax2 >= 1e-3 * (1 - 1e-12))


def test_random_rotations_are_proper():
    r = random_rotations(make_rng(0), 1000)
    np.testing.assert_allclose(
        r @ np.swapaxes(r, 1, 2), np.broadcast_to(np.eye(3), r.shape), atol=1e-14
    )
    np.testing.assert_allclose(np.linalg.det(r), 1.0, atol=1e-14)
