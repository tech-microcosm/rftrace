import numpy as np
import pytest

from rftrace.scene import MeshError, Scene, TriangleMesh

TRI = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def test_canonical_dtypes_and_readonly():
    m = TriangleMesh(TRI.astype(np.float32), np.array([[0, 1, 2]], dtype=np.int64))
    assert m.vertices.dtype == np.float64 and m.faces.dtype == np.int32
    assert m.material_ids.dtype == np.int32 and m.material_ids.tolist() == [0]
    assert m.vertices.flags.c_contiguous and not m.vertices.flags.writeable
    with pytest.raises(ValueError):
        m.vertices[0, 0] = 1.0


@pytest.mark.parametrize(
    "vertices, faces",
    [
        (np.zeros((3, 2)), [[0, 1, 2]]),  # wrong vertex shape
        (TRI, [[0, 1]]),  # wrong face shape
        (TRI, [[0, 1, 3]]),  # index out of bounds
        (TRI, [[-1, 1, 2]]),  # negative index
        (np.where(np.eye(3, dtype=bool), np.nan, TRI), [[0, 1, 2]]),  # non-finite
        (np.where(np.eye(3, dtype=bool), np.inf, TRI), [[0, 1, 2]]),
        (TRI, [[0.0, 1.0, 2.0]]),  # float indices
    ],
)
def test_validation_errors(vertices, faces):
    with pytest.raises(MeshError):
        TriangleMesh(vertices, np.asarray(faces))


def test_material_id_validation():
    with pytest.raises(MeshError):
        TriangleMesh(TRI, [[0, 1, 2]], material_ids=[-1])
    with pytest.raises(MeshError):
        TriangleMesh(TRI, [[0, 1, 2]], material_ids=[0, 0])
    with pytest.raises(MeshError):
        Scene(TriangleMesh(TRI, [[0, 1, 2]], material_ids=[1]), [0], materials=("only",))


def test_degenerate_detection():
    v = np.vstack([TRI, [[2.0, 0.0, 0.0]], [[0.5, 1e-13, 0.0]]])
    faces = np.array([[0, 1, 2], [0, 0, 2], [0, 1, 3], [0, 3, 4]])
    with pytest.raises(MeshError, match="3 degenerate"):
        TriangleMesh(v, faces)
    m = TriangleMesh(v, faces, allow_degenerate=True)
    # face 1: repeated index; face 2: collinear; face 3: height/length ~ 5e-14 < 1e-12
    assert m.degenerate_faces().tolist() == [False, True, True, True]
    # the criterion is scale invariant
    assert m.transformed(translation=(0, 0, 0)).degenerate_faces().tolist() == [
        False, True, True, True,
    ]  # fmt: skip
    scaled = TriangleMesh(v * 1e6, faces, allow_degenerate=True)
    assert scaled.degenerate_faces().tolist() == [False, True, True, True]


def test_aabb_diagonal_normals_areas():
    v = TRI * [2.0, 3.0, 1.0] + [1.0, -1.0, 5.0]
    m = TriangleMesh(np.vstack([v, [[100.0, 100.0, 100.0]]]), [[0, 1, 2]])
    np.testing.assert_array_equal(
        m.aabb(), [[1.0, -1.0, 5.0], [3.0, 2.0, 5.0]]
    )  # unused vertex ignored
    assert m.diagonal() == pytest.approx(np.sqrt(13.0), rel=1e-15)
    np.testing.assert_allclose(m.face_normals(), [[0.0, 0.0, 1.0]], atol=1e-15)
    assert m.face_areas()[0] == pytest.approx(3.0, rel=1e-15)


def test_transform_rejects_reflection_and_concatenate_offsets():
    m = TriangleMesh(TRI, [[0, 1, 2]], material_ids=[2])
    with pytest.raises(MeshError):
        m.transformed(rotation=np.diag([1.0, 1.0, -1.0]))
    merged = TriangleMesh.concatenate([m, m.transformed(translation=(0, 0, 1))])
    assert merged.faces.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert merged.material_ids.tolist() == [2, 2]


def test_scene_from_meshes_and_origin():
    a = TriangleMesh(TRI + 1e6, [[0, 1, 2]])
    b = TriangleMesh(TRI + [1e6, 1e6, 1e6 + 2.0], [[0, 2, 1]])
    s = Scene.from_meshes([a, b], origin="aabb_center")
    assert s.geom_ids.tolist() == [0, 1]
    np.testing.assert_array_equal(s.origin, [1e6 + 0.5, 1e6 + 0.5, 1e6 + 1.0])
    np.testing.assert_array_equal(s.world_vertices(), np.vstack([a.vertices, b.vertices]))
    lo, hi = s.aabb()
    np.testing.assert_array_equal(lo, -hi)  # centred
    g = s.backend_arrays()
    assert g.vertices.dtype == np.float32 and g.indices.dtype == np.uint32
    assert g.geom_ids.dtype == np.uint32 and g.vertices.flags.c_contiguous
    np.testing.assert_array_equal(g.vertices, s.mesh.vertices.astype(np.float32))
    assert s.checksums()["scene"] != Scene.from_meshes([a, b]).checksums()["scene"]


def test_closed_oriented_detection():
    from rftrace.scene.synthetic import _unit_box_template

    v, f = _unit_box_template(True)
    assert TriangleMesh(v, f).is_closed_oriented()
    flipped = f.copy()
    flipped[0] = flipped[0][[0, 2, 1]]
    assert not TriangleMesh(v, flipped).is_closed_oriented()
    assert not TriangleMesh(v, f[:-1]).is_closed_oriented()
