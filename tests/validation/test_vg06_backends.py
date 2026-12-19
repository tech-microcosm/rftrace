"""V-G-06 — Numerical stress characterization on Embree and OptiX (no pass/fail gate).

Measures (docs/validation-plan.md §2) how Embree 4 and OptiX 9.1 compare against the FP64
reference under:
  1. Grazing incidence (1e-2 ... 1e-6 rad)
  2. Thin slabs (1e-2 ... 1e-6 * D)
  3. Large scene offsets (1e2 ... 1e6 m) in world vs local frames
  4. Self-intersection rate after ray offsets (tmin = 0, 1e-6*D, 1e-5*D, 1e-4*D, 1e-3*D)

Run with `pytest tests/validation/test_vg06_backends.py -s` to print full tables.
"""

import numpy as np
import pytest

from rftrace.backends import EmbreeBackend, OptiXBackend
from rftrace.rays import RayBatch
from rftrace.reference import intersect
from rftrace.scene import Scene, TriangleMesh
from rftrace.scene.synthetic import _unit_box_template

pytestmark = pytest.mark.gpu


def _run_both(scene: Scene, rays: RayBatch):
    with EmbreeBackend(robust=True) as emb, OptiXBackend(compact=True) as opt:
        emb.build(scene)
        opt.build(scene)
        he, _ = emb.closest_hit(rays)
        ho, _ = opt.closest_hit(rays)
    return he, ho


def test_vg06_grazing_backends():
    rng = np.random.Generator(np.random.PCG64(610))
    tri = np.array([[-10.0, -10.0, 10.3], [10.0, -10.0, 10.3], [-10.0, 10.0, 10.3]])
    scene = Scene.from_meshes([TriangleMesh(tri, [[0, 1, 2]])])
    d_scale = scene.diagonal()
    n = 1000

    print("\nV-G-06 grazing (Embree & OptiX vs FP64, plane z=10.3 m, D=28.3 m, t=5 m)")
    print(
        f"{'alpha':>8} {'hit64':>6} {'emb_hit':>7} {'emb_max/D':>10}"
        f" {'opt_hit':>7} {'opt_max/D':>10}"
    )
    for alpha in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        uv = rng.uniform(0.05, 0.45, (n, 2))
        p = tri[0] + uv[:, :1] * (tri[1] - tri[0]) + uv[:, 1:] * (tri[2] - tri[0])
        phi = rng.uniform(0, 2 * np.pi, n)
        d = np.column_stack(
            [np.cos(alpha) * np.cos(phi), np.cos(alpha) * np.sin(phi), -np.sin(alpha) * np.ones(n)]
        )
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        rays = RayBatch(p - 5.0 * d, d, 0.0, np.inf)
        href = intersect(scene, rays)
        he, ho = _run_both(scene, rays)
        e_emb = np.max(np.abs(he.t[he.hit] - href.t[he.hit])) / d_scale if he.hit.any() else np.nan
        e_opt = np.max(np.abs(ho.t[ho.hit] - href.t[ho.hit])) / d_scale if ho.hit.any() else np.nan
        print(
            f"{alpha:8.0e} {href.hit.mean():6.3f} {he.hit.mean():7.3f} {e_emb:10.2e} "
            f"{ho.hit.mean():7.3f} {e_opt:10.2e}"
        )
        assert np.isfinite(href.t[href.hit]).all()


def test_vg06_thin_slabs_backends():
    rng = np.random.Generator(np.random.PCG64(611))
    v_box, f_box = _unit_box_template(True)
    # 10x10 m outer box of thickness h (D ~ 14.14 m)
    n = 1000
    print("\nV-G-06 thin slabs (10x10 m slab, thickness h, rays from z=+5 m down)")
    print(f"{'h/D':>8} {'h_m':>10} {'emb_ok':>7} {'emb_max/D':>10} {'opt_ok':>7} {'opt_max/D':>10}")
    for rel_h in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        h = rel_h * 14.142135623730951
        mesh = TriangleMesh(v_box * [10.0, 10.0, h], f_box)
        scene = Scene.from_meshes([mesh])
        d_scale = scene.diagonal()
        xy = rng.uniform(-4.0, 4.0, (n, 2))
        origins = np.column_stack([xy, np.full(n, 5.0)])
        dirs = np.tile([0.0, 0.0, -1.0], (n, 1))
        rays = RayBatch(origins, dirs, 0.0, np.inf)
        href = intersect(scene, rays)
        he, ho = _run_both(scene, rays)
        # Check whether the front (top) slab face is hit first vs leaking to bottom face
        emb_front = he.hit & (np.abs(he.t - href.t) <= 0.1 * h)
        opt_front = ho.hit & (np.abs(ho.t - href.t) <= 0.1 * h)
        e_emb = np.max(np.abs(he.t[he.hit] - href.t[he.hit])) / d_scale if he.hit.any() else np.nan
        e_opt = np.max(np.abs(ho.t[ho.hit] - href.t[ho.hit])) / d_scale if ho.hit.any() else np.nan
        print(
            f"{rel_h:8.0e} {h:10.2e} {emb_front.mean():7.3f} {e_emb:10.2e} "
            f"{opt_front.mean():7.3f} {e_opt:10.2e}"
        )
        assert href.hit.all()


def test_vg06_offsets_and_self_intersection():
    rng = np.random.Generator(np.random.PCG64(612))
    v_box, f_box = _unit_box_template(True)
    local_mesh = TriangleMesh(v_box * 10.0, f_box)
    d_box = local_mesh.diagonal()
    n = 1000

    # Offset test
    axis = rng.integers(0, 3, n)
    target = rng.uniform(-4.0, 4.0, (n, 3))
    target[np.arange(n), axis] = -5.0
    w = np.zeros((n, 3))
    w[np.arange(n), axis] = -1.0
    w += rng.uniform(-0.5, 0.5, (n, 3)) * (w == 0)
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    o_local = target + 20.0 * w
    d = -w
    href_local = intersect(Scene.from_meshes([local_mesh]), RayBatch(o_local, d, 0.0, np.inf))

    print(f"\nV-G-06 world-offset FP32 backends (10 m box, D={d_box:.2f} m; max |dt| in m)")
    print(f"{'offset_m':>9} {'emb_hit':>7} {'emb_max_m':>10} {'opt_hit':>7} {'opt_max_m':>10}")
    for offset in (0.0, 1e2, 1e3, 1e4, 1e5, 1e6):
        shift = np.full(3, offset / np.sqrt(3.0))
        scene = Scene.from_meshes([TriangleMesh(local_mesh.vertices + shift, f_box)])
        rays = RayBatch(o_local + shift, d, 0.0, np.inf)
        he, ho = _run_both(scene, rays)
        e_emb = np.max(np.abs(he.t[he.hit] - href_local.t[he.hit])) if he.hit.any() else np.nan
        e_opt = np.max(np.abs(ho.t[ho.hit] - href_local.t[ho.hit])) if ho.hit.any() else np.nan
        print(
            f"{offset:9.0e} {he.hit.mean():7.3f} {e_emb:10.2e} {ho.hit.mean():7.3f} {e_opt:10.2e}"
        )
        assert np.isfinite(href_local.t).all()

    # Self-intersection after hit-point ray re-emission (reflected/transmitted secondary rays)
    # Emit rays directly from the FP32 hit points found on an oblique triangle at z=10.3
    tri = np.array([[-10.0, -10.0, 10.3], [10.0, -10.0, 10.3], [-10.0, 10.0, 10.3]])
    scene = Scene.from_meshes([TriangleMesh(tri, [[0, 1, 2]])])
    d_tri = scene.diagonal()
    uv = rng.uniform(0.1, 0.4, (n, 2))
    p = tri[0] + uv[:, :1] * (tri[1] - tri[0]) + uv[:, 1:] * (tri[2] - tri[0])
    d_in = rng.normal(size=(n, 3))
    d_in[:, 2] = -np.abs(d_in[:, 2]) - 0.1
    d_in /= np.linalg.norm(d_in, axis=1, keepdims=True)
    primary = RayBatch(p - 15.0 * d_in, d_in, 0.0, np.inf)
    he_p, ho_p = _run_both(scene, primary)
    p_emb = he_p.points(primary)
    p_opt = ho_p.points(primary)
    # Re-launch upward (reflected) from hit point with various tmin offsets
    d_out = d_in.copy()
    d_out[:, 2] = -d_out[:, 2]

    print(f"\nV-G-06 self-intersection on secondary ray from FP32 hit point (D={d_tri:.2f} m)")
    print(f"{'tmin/D':>8} {'tmin_m':>10} {'emb_self':>9} {'opt_self':>9}")
    for rel_tmin in (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
        tmin = rel_tmin * d_tri
        he_s, _ = _run_both(scene, RayBatch(p_emb, d_out, tmin, np.inf))
        _, ho_s = _run_both(scene, RayBatch(p_opt, d_out, tmin, np.inf))
        print(f"{rel_tmin:8.0e} {tmin:10.2e} {he_s.hit.mean():9.3f} {ho_s.hit.mean():9.3f}")
