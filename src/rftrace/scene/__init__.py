"""Scene data model and deterministic synthetic generators."""

from rftrace.scene.mesh import MeshError, TriangleMesh
from rftrace.scene.scene import BackendGeometry, Scene
from rftrace.scene.synthetic import GENERATORS, boxes, city, soup, spheres

__all__ = [
    "GENERATORS",
    "BackendGeometry",
    "MeshError",
    "Scene",
    "TriangleMesh",
    "boxes",
    "city",
    "soup",
    "spheres",
]
