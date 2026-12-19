# Geometry Layer — Data Contracts and Intersection Conventions (M1)

Authoritative description of the backend-neutral geometry data model in `src/rftrace/` and of
the conventions every backend (Embree, OptiX, custom CUDA, Vulkan RT) is compared against.
Frames, units, and winding follow [ADR-010](decisions.md) /
[`models/conventions.md`](models/conventions.md).

## 1. Units, frames, precision

- Metres, right-handed Cartesian, z up. Ray parameter `t` is a distance in metres (unit
  directions).
- **Scene-local frame.** `Scene.mesh.vertices` are FP64 coordinates relative to
  `Scene.origin` (world = local + origin). Rays, hits, and tolerances are expressed in the
  local frame. `Scene.from_meshes(..., origin="aabb_center")` recentres large-coordinate
  geometry in FP64 before any FP32 conversion.
- **FP32 for backends** is derived by round-to-nearest from FP64 local coordinates only
  (`Scene.backend_arrays()`, `RayBatch.backend_arrays()`). Never convert world coordinates to
  FP32 (see §7: at a 1 km offset, input quantization alone gives ≈5e-5 m `t` error, ≈0.03 rad
  of phase at 28 GHz).
- `D` denotes the scene AABB diagonal (`Scene.diagonal()`), the length scale for tolerances.

## 2. Triangle mesh (`rftrace.scene.TriangleMesh`)

| Array | dtype | shape | Contract |
|---|---|---|---|
| `vertices` | float64 | `(N, 3)` | finite |
| `faces` | int32 | `(M, 3)` | `0 ≤ index < N` |
| `material_ids` | int32 | `(M,)` | `≥ 0`, index into the scene material table |

- Arrays are copied to C-contiguous canonical dtypes and are read-only after construction.
- Geometric normal: `n = (v1 − v0) × (v2 − v0)`; closed generated surfaces are oriented
  outward (CCW seen from outside). `is_closed_oriented()` checks that every edge is shared by
  exactly two faces with opposite orientation.
- **Degenerate faces** (repeated index, or `2·area ≤ 1e-12 · L_max²`, a scale-invariant
  height/length ratio) are rejected unless `allow_degenerate=True`.

## 3. Rays and hits (`rftrace.rays`)

`RayBatch` (SoA, float64): `origins (R,3)`, `directions (R,3)` with `| |d| − 1 | ≤ 1e-12`,
`tmin (R,)` finite `≥ 0`, `tmax (R,)` `≥ tmin` (may be `+inf`). The valid parameter interval
is the closed `[tmin, tmax]`. `RayBatch.create` broadcasts one origin and normalizes in FP64.

`HitBatch`: `t` float64 (`+inf` on miss), `prim_id` int32 (`−1` on miss, index into the
merged face array), `geom_id` int32 (`−1` on miss), barycentrics `u`, `v` float64 (`NaN` on
miss) with hit point `(1 − u − v)·v0 + u·v1 + v·v2` — the Embree and OptiX convention.

### Ray generators

| Generator | Definition |
|---|---|
| `coherent(eye, look_at, w, h, fov_y_deg, up)` | pinhole grid through pixel centres; row-major from the top row; vertical FOV `fov_y_deg`; aspect `w/h` |
| `point_source(origin, n)` | Fibonacci sphere: `z_i = 1 − (2i+1)/n`, `φ_i = i·π(3 − √5)`; deterministic, no seed |
| `incoherent(aabb, n, seed)` | origins uniform in the AABB, then directions uniform on the sphere (`z ~ U[−1,1]`, `φ ~ U[0,2π)`) |

## 4. Synthetic scenes (`rftrace.scene.synthetic`)

All generators take `(target_triangles, seed, **params)`, draw from
`numpy.random.Generator(PCG64(seed))`, and return a `Scene` whose `metadata` records generator,
seed, parameters, target, and the exact produced count. Pinned digests:
`tests/unit/test_checksum_pins.py` (numpy 2.5.5).

| Generator | Produced triangles | Geometry |
|---|---|---|
| `boxes` | `12·max(1, round(T/12))` | random centres in a cube of side `extent`, per-axis sizes `U(size_range)`, rotations uniform on SO(3); boxes may intersect; one geometry |
| `city` | `2 + 10·max(1, round((T−2)/10))` | street grid of `lots_per_block²` axis-aligned buildings per block (10 tri: no bottom face, which would be coplanar with the ground); ground rectangle at `z = 0` (2 tri, normal +z); geometry/material 0 = ground, 1 = buildings; walls meet the ground in T-junctions |
| `spheres` | `20·4^L·max(1, round(T/(20·4^L)))` | icospheres (level `L`, shared vertices, closed) with random centres/radii; may intersect |
| `soup` | exactly `T` | independent triangles: vertices `c + s·u_j`, `s ~ LogNormal(ln median, σ)`, `u_j` uniform unit vectors; slivers (`2·area/L_max² < 1e-3`) redrawn |

## 5. FP64 reference intersector (`rftrace.reference.intersect`)

Brute-force vectorized Möller–Trumbore over all (ray, triangle) pairs in FP64, chunked to a
memory budget (default 256 MiB, ≈192 B per pair); results are independent of the budget.
Throughput ≈7e6 pairs/s on the reference laptop (adequate for GB-1 accuracy runs,
`M ≤ 1e4`, `R ≤ 1e5`).

**Conventions** (backends are compared against these):

1. **Two-sided** — no back-face culling.
2. **Closed triangle** — `u ≥ 0, v ≥ 0, u + v ≤ 1` (edges and vertices hit), evaluated on
   FP64-rounded barycentrics. The reference is therefore *not* watertight in principle; rays
   through edges are flagged non-robust.
3. **Closed interval** — `tmin ≤ t ≤ tmax`.
4. **Parallel** — `|det| ≤ 1e-14·|e1|·|e2|` is a miss; rays in the triangle plane never hit.
5. **Closest hit** — minimal `t`; exact ties go to the lowest primitive index.
6. **Any hit** — the valid hit with the lowest primitive index; other backends may return
   any valid hit, so only hit/miss is compared.

**Robustness data** (`robustness=True`): `edge_margin = min(u, v, 1 − u − v)` and `second_t`
(next-nearest hit on another triangle). `Robustness.non_robust(hits, D)` implements the GB-1
split: margin `< 1e-4` or `second_t − t < 1e-4·D`.

## 6. Analytic references (`rftrace.reference.analytic`)

Both primitives are closed two-sided surfaces; `t` is the first crossing in `[tmin, tmax]`
(exit point for origins inside).

- `ray_sphere`: discriminant `Δ = r² − |f + b d|²` (no `b² − c` cancellation) and roots
  `q = b + sign(b)√Δ`, `t = {c/q, q}`; tangent rays hit.
- `ray_aabb`: slab method returning `(t, t_enter, t_exit)`. **NaN case:** for `d_i = 0` and an
  origin exactly on a slab plane, `(lo_i − o_i)/d_i = 0/0 = NaN`, and NaN propagation through
  min/max is implementation-specific (IEEE `fmin/fmax` drop NaN, SSE `minps` returns the second
  operand). The reference special-cases `d_i = 0` (`±0`): the slab is `(−∞, ∞)` if
  `lo_i ≤ o_i ≤ hi_i` (boundary included) and empty otherwise.

## 7. Known numerical behaviour (V-G-06 precursor, characterization only)

From `tests/validation/test_vg06_characterization.py` (SIM-20261207-001):

- FP64 reference at grazing angles down to 1e-8 rad: `|Δt|/D ≤ 3e-17`.
- **FP32-quantized inputs at grazing incidence** (plane at `z = 10.3 m`): `|Δt|/D` grows
  ≈ `ulp/sin α` — 4e-6 at 1e-3 rad, 1e-4 at 1e-4 rad, 8e-3 at 1e-6 rad; below 1e-7 rad about
  30 % of rays miss. Rays this grazing would fail GB-1 A1 (`1e-5·D`) on any FP32 backend
  without being flagged by the current edge-margin/gap criteria (open issue, see
  `docs/validation-plan.md` §4).
- **Large offsets:** with a 10 m box at distance `O` from the origin, FP32 world coordinates
  give max `|Δt|` of 1.5e-6 m (O = 0), 4.9e-5 m (1 km), 5.5e-4 m (10 km), and 5.9e-2 m
  (1000 km), i.e. up to 35 rad of phase at 28 GHz. FP32 local coordinates stay at 1.5e-6 m. FP64
  world coordinates stay ≤ 7e-11 m.
