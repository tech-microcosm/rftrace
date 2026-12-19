"""V-G-06 precursor — characterization only (no accuracy gate; master_rules §9, validation plan).

Measures how the FP64 reference behaves at grazing incidence and how input quantization to
FP32 (what an FP32 backend receives) perturbs ``t`` as the scene is moved away from the
origin. Errors are against exact references (rational arithmetic on the FP64 inputs, or the
FP64 local-frame value). Run ``pytest tests/validation/test_vg06_characterization.py -s`` to see
the tables; the observations are recorded in docs/simulation-journal.md.

Assertions only check that the characterization ran (finite results, expected hit counts for
the FP64 path) — never an accuracy threshold.
"""

from fractions import Fraction

import numpy as np
import pytest

from rftrace.rays import RayBatch
from rftrace.reference import intersect, ray_aabb
from rftrace.scene import TriangleMesh
from rftrace.scene.synthetic import _unit_box_template

C0 = 299_792_458.0
LAMBDA_28GHZ = C0 / 28e9


def _f32(a):
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def _grazing_rows(z0: float):
    rng = np.random.Generator(np.random.PCG64(606))
    tri = np.array([[-10.0, -10.0, z0], [10.0, -10.0, z0], [-10.0, 10.0, z0]])
    mesh, mesh32 = TriangleMesh(tri, [[0, 1, 2]]), TriangleMesh(_f32(tri), [[0, 1, 2]])
    d_scale = mesh.diagonal()
    n = 1000
    rows = []
    for alpha in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
        uv = rng.uniform(0.05, 0.45, (n, 2))
        p = tri[0] + uv[:, :1] * (tri[1] - tri[0]) + uv[:, 1:] * (tri[2] - tri[0])
        phi = rng.uniform(0, 2 * np.pi, n)
        d = np.column_stack([np.cos(alpha) * np.cos(phi), np.cos(alpha) * np.sin(phi),
                             -np.sin(alpha) * np.ones(n)])  # fmt: skip
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = p - 5.0 * d
        rays = RayBatch(o, d, 0.0, np.inf)
        # exact plane-crossing distance for the FP64 inputs: t = (z0 - o_z) / d_z
        zt = Fraction(float(tri[0, 2]))
        t_exact = np.array(
            [
                float((zt - Fraction(oz)) / Fraction(dz))
                for oz, dz in zip(o[:, 2], d[:, 2], strict=True)
            ]
        )
        h64 = intersect(mesh, rays)
        r32 = RayBatch.create(_f32(o), _f32(d))  # FP32-quantized inputs, renormalized in FP64
        h32 = intersect(mesh32, r32)
        e64 = np.abs(h64.t - t_exact)[h64.hit] / d_scale
        e32 = np.abs(h32.t - t_exact)[h32.hit] / d_scale
        rows.append((alpha, h64.hit.mean(), e64.max(), np.percentile(e64, 99),
                     h32.hit.mean(), e32.max() if e32.size else np.nan))  # fmt: skip
    return rows


def _offset_rows():
    rng = np.random.Generator(np.random.PCG64(607))
    size = np.array([10.0, 10.0, 10.0])
    v, f = _unit_box_template(True)
    local = v * size  # box centred at the local origin
    d_box = float(np.linalg.norm(size))
    n = 1000
    # rays from 20 m away toward interior face points (robust: >= 10% from edges)
    axis = rng.integers(0, 3, n)
    target = rng.uniform(-0.4, 0.4, (n, 3)) * size
    target[np.arange(n), axis] = -0.5 * size[axis]
    w = np.zeros((n, 3))
    w[np.arange(n), axis] = -1.0
    w += rng.uniform(-0.5, 0.5, (n, 3)) * (w == 0)
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    o_local = target + 20.0 * w
    d = -w
    t_ref = ray_aabb(RayBatch(o_local, d, 0.0, np.inf), -0.5 * size, 0.5 * size)[0]
    rows = []
    for offset in (0.0, 1e2, 1e3, 1e4, 1e5, 1e6):
        shift = np.full(3, offset / np.sqrt(3.0))
        world = TriangleMesh(local + shift, f)
        rays_w = RayBatch(o_local + shift, d, 0.0, np.inf)
        h64 = intersect(world, rays_w)  # FP64 in world coordinates
        world32 = TriangleMesh(_f32(local + shift), f)
        h32w = intersect(world32, RayBatch.create(_f32(o_local + shift), _f32(d)))  # FP32 world
        local32 = TriangleMesh(_f32(local), f)
        h32l = intersect(local32, RayBatch.create(_f32(o_local), _f32(d)))  # FP32 local frame
        err = [
            np.max(np.abs(h.t - t_ref)[h.hit]) if h.hit.any() else np.nan for h in (h64, h32w, h32l)
        ]
        rows.append((offset, h64.hit.mean(), h32w.hit.mean(), *err))
    return rows, d_box


@pytest.mark.parametrize("z0", [0.0, 10.3])
def test_grazing_incidence_characterization(z0):
    rows = _grazing_rows(z0)
    print(f"\nV-G-06 grazing (plane z={z0} m, D=28.3 m, t=5 m, 1000 rays/angle; errors / D)")
    print(
        f"{'alpha_rad':>10} {'hit64':>6} {'max_e64':>10} {'p99_e64':>10}"
        f" {'hit32in':>8} {'max_e32in':>10}"
    )
    for a, h64, m64, p64, h32, m32 in rows:
        print(f"{a:10.0e} {h64:6.3f} {m64:10.2e} {p64:10.2e} {h32:8.3f} {m32:10.2e}")
    assert all(r[1] == 1.0 for r in rows)  # FP64 path hits every interior target
    assert all(np.isfinite(r[2]) for r in rows)


def test_large_offset_characterization():
    rows, d_box = _offset_rows()
    k = 2 * np.pi / LAMBDA_28GHZ
    print(f"\nV-G-06 large offset (10 m box, D={d_box:.2f} m, 1000 robust rays; max |dt| in m;"
          " phase at 28 GHz in rad)")  # fmt: skip
    print(f"{'offset_m':>9} {'hit64':>6} {'hit32w':>7} {'fp64_world':>11} {'fp32_world':>11}"
          f" {'fp32_local':>11} {'phase32w':>9}")  # fmt: skip
    for off, h64, h32, e64, e32w, e32l in rows:
        print(
            f"{off:9.0e} {h64:6.3f} {h32:7.3f} {e64:11.2e} {e32w:11.2e} {e32l:11.2e}"
            f" {k * e32w:9.2e}"
        )
    assert all(r[1] == 1.0 for r in rows)
    assert all(np.isfinite(r[3]) and np.isfinite(r[5]) for r in rows)
