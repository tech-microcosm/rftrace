"""Deterministic synthetic scene generators for GB-1 and validation (docs/geometry.md §4).

Every generator takes a target triangle count and a seed, uses
``numpy.random.Generator(PCG64(seed))`` as its only randomness source, and returns a
:class:`Scene` whose ``metadata`` records the generator, parameters, seed, target, and the
exact triangle count produced. The same arguments reproduce bit-identical arrays (on the
same NumPy version; the generator algorithms are pinned by numpy==2.5.5).

All coordinates are metres in a right-handed z-up frame (ADR-010). Closed components
(boxes, icospheres) are consistently oriented with outward normals (CCW seen from outside).
"""

from __future__ import annotations

import functools
import math

import numpy as np

from rftrace.scene.mesh import TriangleMesh
from rftrace.scene.scene import Scene
from rftrace.util.rng import make_rng

TRIANGLES_PER_BOX = 12
TRIANGLES_PER_BUILDING = 10  # box without the bottom face (it would be coplanar with the ground)
SOUP_MIN_SHAPE_QUALITY = 1e-3  # reject slivers: 2·area / L_max² below this


def _check_target(target: int) -> int:
    if not isinstance(target, (int, np.integer)) or target < 1:
        raise ValueError(f"target_triangles must be a positive integer, got {target!r}")
    return int(target)


def _orient_outward(vertices: np.ndarray, faces: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Flip faces whose normal points toward ``center`` (valid for convex templates only)."""
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    normal = np.cross(v1 - v0, v2 - v0)
    inward = np.einsum("ij,ij->i", normal, (v0 + v1 + v2) / 3 - center) < 0
    out = faces.copy()
    out[inward] = out[inward][:, [0, 2, 1]]
    return out


# ------------------------------------------------------------------------------ templates


@functools.cache
def _unit_box_template(with_bottom: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Unit cube ``[-0.5, 0.5]^3``: 8 corners (index = x + 2y + 4z bits), 12 or 10 faces."""
    corners = np.array(
        [[x - 0.5, y - 0.5, z - 0.5] for z in (0, 1) for y in (0, 1) for x in (0, 1)], np.float64
    )
    faces = []
    for axis in range(3):
        for side in (0, 1):
            if not with_bottom and axis == 2 and side == 0:
                continue
            quad = [i for i in range(8) if (i >> axis) & 1 == side]  # 4 corners, bit order
            a, b, c, d = quad
            faces += [[a, b, d], [a, d, c]]  # (a, b, d, c) traverses the quad's boundary
    f = _orient_outward(corners, np.array(faces, np.int32), np.zeros(3))
    corners.flags.writeable = False
    f.flags.writeable = False
    return corners, f


@functools.cache
def icosphere_template(level: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit icosphere: icosahedron subdivided ``level`` times (20·4^level faces; shared)."""
    if level < 0:
        raise ValueError("level must be >= 0")
    phi = (1 + math.sqrt(5)) / 2
    v = [[-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
         [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
         [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]]  # fmt: skip
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
         [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
         [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
         [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]  # fmt: skip
    verts = [np.array(p, np.float64) / np.linalg.norm(p) for p in v]
    faces = [tuple(t) for t in f]
    for _ in range(level):
        cache: dict[tuple[int, int], int] = {}

        def midpoint(i: int, j: int, cache: dict[tuple[int, int], int] = cache) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in cache:
                m = verts[i] + verts[j]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        new = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    vertices = np.array(verts, np.float64)
    out = _orient_outward(vertices, np.array(faces, np.int32), np.zeros(3))
    vertices.flags.writeable = False
    out.flags.writeable = False
    return vertices, out


def random_rotations(rng: np.random.Generator, n: int) -> np.ndarray:
    """``(n, 3, 3)`` rotations uniform on SO(3) (Shoemake's unit-quaternion method)."""
    u1, u2, u3 = rng.random((3, n))
    a, b = np.sqrt(1 - u1), np.sqrt(u1)
    w, x = a * np.sin(2 * np.pi * u2), a * np.cos(2 * np.pi * u2)
    y, z = b * np.sin(2 * np.pi * u3), b * np.cos(2 * np.pi * u3)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def _instances(
    template: tuple[np.ndarray, np.ndarray], linear: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Instance a template ``k`` times: ``x' = L_k x + t_k`` (all ``det L_k > 0``)."""
    tv, tf = template
    k = len(offsets)
    verts = np.einsum("kij,vj->kvi", linear, tv) + offsets[:, None, :]
    faces = tf[None, :, :] + (np.arange(k, dtype=np.int64) * len(tv))[:, None, None]
    return verts.reshape(-1, 3), faces.reshape(-1, 3)


def _metadata(name: str, seed: int | None, target: int, produced: int, **params) -> dict:
    return {
        "generator": name,
        "seed": seed,
        "target_triangles": target,
        "triangles": produced,
        "params": params,
    }


# ----------------------------------------------------------------------------- generators


def boxes(
    target_triangles: int,
    seed: int,
    *,
    extent: float = 100.0,
    size_range: tuple[float, float] = (0.5, 5.0),
) -> Scene:
    """Randomly placed, rotated, anisotropically scaled boxes (12 triangles each).

    ``n = max(1, round(target / 12))`` boxes; centres uniform in ``[-extent/2, extent/2]^3``;
    edge lengths uniform in ``size_range`` per axis; rotations uniform on SO(3). Boxes may
    intersect each other (by design: BVH overlap). One geometry (``geom_id = 0``).
    """
    target = _check_target(target_triangles)
    rng = make_rng(seed)
    n = max(1, round(target / TRIANGLES_PER_BOX))
    centers = rng.uniform(-extent / 2, extent / 2, (n, 3))
    sizes = rng.uniform(size_range[0], size_range[1], (n, 3))
    rot = random_rotations(rng, n)
    linear = rot * sizes[:, None, :]  # R @ diag(s)
    v, f = _instances(_unit_box_template(True), linear, centers)
    mesh = TriangleMesh(v, f)
    meta = _metadata("boxes", seed, target, mesh.n_faces, n_boxes=n, extent=extent,
                     size_range=list(size_range))  # fmt: skip
    return Scene.from_meshes([mesh], metadata=meta)


def city(
    target_triangles: int,
    seed: int,
    *,
    block_size: float = 60.0,
    street_width: float = 20.0,
    lots_per_block: int = 2,
    footprint_fraction: tuple[float, float] = (0.6, 0.9),
    height_range: tuple[float, float] = (10.0, 60.0),
    ground_margin: float = 20.0,
) -> Scene:
    """Manhattan-style city: axis-aligned box buildings on a street grid over a ground plane.

    ``n = max(1, round((target - 2) / 10))`` buildings, 10 triangles each (no bottom face),
    filling ``lots_per_block × lots_per_block`` lots per block, blocks row-major on a near-square
    grid (the last block may be partial). Block pitch is ``block_size + street_width``. Each
    building's footprint is a random fraction of its lot (per axis) with a random offset that
    keeps it inside the lot; heights are uniform in ``height_range``. Ground: one rectangle
    (2 triangles, normal +z) at ``z = 0`` covering the grid plus ``ground_margin``. Building
    walls meet the ground along T-junctions (not shared vertices).

    Geometry IDs: ground 0, buildings 1. Materials: ``("ground", "building")``.
    """
    target = _check_target(target_triangles)
    rng = make_rng(seed)
    n = max(1, round((target - 2) / TRIANGLES_PER_BUILDING))
    per_block = lots_per_block**2
    n_blocks = math.ceil(n / per_block)
    nbx = math.ceil(math.sqrt(n_blocks))
    nby = math.ceil(n_blocks / nbx)
    pitch = block_size + street_width
    lot = block_size / lots_per_block
    width_x, width_y = nbx * pitch - street_width, nby * pitch - street_width
    x0, y0 = -width_x / 2, -width_y / 2

    k = np.arange(n)
    block, lot_idx = k // per_block, k % per_block
    bx, by = block % nbx, block // nbx
    lx, ly = lot_idx % lots_per_block, lot_idx // lots_per_block
    lot_min = np.stack([x0 + bx * pitch + lx * lot, y0 + by * pitch + ly * lot], -1)
    frac = rng.uniform(footprint_fraction[0], footprint_fraction[1], (n, 2))
    foot = frac * lot
    offset = rng.random((n, 2)) * (lot - foot)
    height = rng.uniform(height_range[0], height_range[1], n)
    centers = np.column_stack([lot_min + offset + foot / 2, height / 2])
    linear = np.zeros((n, 3, 3))
    linear[:, 0, 0], linear[:, 1, 1], linear[:, 2, 2] = foot[:, 0], foot[:, 1], height
    bv, bf = _instances(_unit_box_template(False), linear, centers)
    buildings = TriangleMesh(bv, bf, np.ones(len(bf), np.int32))

    gx, gy = width_x / 2 + ground_margin, width_y / 2 + ground_margin
    ground = TriangleMesh(
        np.array([[-gx, -gy, 0.0], [gx, -gy, 0.0], [gx, gy, 0.0], [-gx, gy, 0.0]]),
        np.array([[0, 1, 2], [0, 2, 3]]),  # CCW seen from +z
    )
    produced = ground.n_faces + buildings.n_faces
    meta = _metadata(
        "city", seed, target, produced, n_buildings=n, blocks=[nbx, nby], block_size=block_size,
        street_width=street_width, lots_per_block=lots_per_block,
        footprint_fraction=list(footprint_fraction), height_range=list(height_range),
        ground_margin=ground_margin,
    )  # fmt: skip
    return Scene.from_meshes([ground, buildings], materials=("ground", "building"), metadata=meta)


def spheres(
    target_triangles: int,
    seed: int,
    *,
    level: int = 2,
    extent: float = 100.0,
    radius_range: tuple[float, float] = (0.5, 5.0),
) -> Scene:
    """Tessellated spheres: icospheres of subdivision ``level`` (20·4^level triangles each).

    ``n = max(1, round(target / (20·4^level)))`` spheres; centres uniform in
    ``[-extent/2, extent/2]^3``; radii uniform in ``radius_range``. Spheres may intersect.
    """
    target = _check_target(target_triangles)
    rng = make_rng(seed)
    template = icosphere_template(level)
    per = len(template[1])
    n = max(1, round(target / per))
    centers = rng.uniform(-extent / 2, extent / 2, (n, 3))
    radii = rng.uniform(radius_range[0], radius_range[1], n)
    linear = radii[:, None, None] * np.eye(3)[None]
    v, f = _instances(template, linear, centers)
    mesh = TriangleMesh(v, f)
    meta = _metadata("spheres", seed, target, mesh.n_faces, n_spheres=n, level=level,
                     extent=extent, radius_range=list(radius_range))  # fmt: skip
    return Scene.from_meshes([mesh], metadata=meta)


def soup(
    target_triangles: int,
    seed: int,
    *,
    extent: float = 100.0,
    size_median: float = 1.0,
    size_sigma: float = 0.5,
) -> Scene:
    """Exactly ``target`` independent random triangles (unshared vertices, high BVH overlap).

    Triangle ``i``: centroid-anchor ``c_i`` uniform in ``[-extent/2, extent/2]^3``, size
    ``s_i ~ LogNormal(ln(size_median), size_sigma)``, vertices ``c_i + s_i·u_ij`` with ``u_ij``
    uniform on the unit sphere. Slivers with ``2·area / L_max² < 1e-3`` are redrawn (same
    stream, deterministic) so that every triangle is well conditioned.
    """
    target = _check_target(target_triangles)
    rng = make_rng(seed)
    centers = rng.uniform(-extent / 2, extent / 2, (target, 3))
    sizes = rng.lognormal(math.log(size_median), size_sigma, target)
    offsets = np.empty((target, 3, 3))
    todo = np.arange(target)
    redraws = 0
    while todo.size:
        u = rng.normal(size=(todo.size, 3, 3))
        u /= np.linalg.norm(u, axis=2, keepdims=True)
        offsets[todo] = u
        e = offsets[todo]
        e01, e12, e20 = e[:, 1] - e[:, 0], e[:, 2] - e[:, 1], e[:, 0] - e[:, 2]
        lmax2 = np.max(np.stack([(e01**2).sum(1), (e12**2).sum(1), (e20**2).sum(1)]), axis=0)
        quality = np.linalg.norm(np.cross(e01, -e20), axis=1) / lmax2
        todo = todo[quality < SOUP_MIN_SHAPE_QUALITY]
        redraws += todo.size
    v = (centers[:, None, :] + sizes[:, None, None] * offsets).reshape(-1, 3)
    f = np.arange(3 * target, dtype=np.int64).reshape(-1, 3)
    mesh = TriangleMesh(v, f)
    meta = _metadata("soup", seed, target, mesh.n_faces, extent=extent, size_median=size_median,
                     size_sigma=size_sigma, sliver_redraws=int(redraws))  # fmt: skip
    return Scene.from_meshes([mesh], metadata=meta)


GENERATORS = {"boxes": boxes, "city": city, "spheres": spheres, "soup": soup}
