# Validation Plan

Physical/numerical validation is kept separate from performance benchmarking
(`benchmarks/README.md`). Status values: **Planned**, **Implemented** (test exists),
**Passing** (test exists and passes on the recorded environment).

## 1. Principles

- Acceptance criteria are defined before results are interpreted; changes to tolerances are
  recorded here with rationale.
- References are, in order of preference: closed-form solutions; independent FP64
  implementations; published canonical problems; external trusted implementations.
- GPU results are compared to the CPU reference on identical inputs (same FP32 scene/ray arrays).
- FP32 vs FP64, grazing incidence, thin geometry, large coordinates, and robust ray offsets are
  explicit test cases, not afterthoughts.
- Discrepancies are recorded, not averaged away.

## 2. Validation matrix — geometry (M1–M5)

`D` = scene AABB diagonal (m).

| ID | Component | Level | Reference / property | Metric and tolerance | Status |
|---|---|---|---|---|---|
| V-G-01 | Ray–triangle (FP64 ref) | Unit/analytic | Hand-derived hits: interior, edge, vertex, parallel, back-face, behind origin, `tmin`/`tmax` clipping; random rays at known interior targets; ties, robustness flags, chunking invariance | Exact hit/miss; `|Δt| ≤ 1e-12·D`; `|Δu|,|Δv| ≤ 1e-12` (hand) / `1e-10` (random) | **Passing** (52 tests, `tests/validation/test_vg01_ray_triangle.py`; commit `af4e3ae`) |
| V-G-02 | Ray–sphere | Unit/analytic | Closed-form quadratic (stable form) vs hand cases and a 60-digit decimal evaluation of the FP64 inputs (3000 random rays incl. near-tangent; distant spheres) | Exact hit/miss; `|Δt| ≤ 1e-12·D`; surface residual `≤ 1e-12·D` | **Passing** (18 tests, `tests/validation/test_vg02_ray_sphere.py`; commit `af4e3ae`) |
| V-G-03 | Ray–box | Unit/analytic | Slab method, incl. axis-parallel rays, origins on slab planes, `−0.0` components; cross-check of FP64 brute force on a 12-triangle box mesh vs slab (face targets, rays from inside, random rays) | Exact hit/miss; `|Δt| ≤ 1e-12·D`; cross-check disagreements allowed only within `1e-9·D` of a box edge (observed: 0) | **Passing** (20 tests, `tests/validation/test_vg03_ray_box.py`; commit `af4e3ae`) |
| V-G-04 | Embree vs FP64 brute force | Integration | GB-1 small scenes (≤1e4 tri, ≤1e5 rays): all 4 scene types × 3 ray distributions × closest/any, p1 and p8; plus 10k-tri × 10k-ray check | GB-1 criterion A1 (100 % hit/miss, prim_id, geom_id, any-hit on robust rays; `|Δt| ≤ 1e-5·D`) | **Passing** (13 tests, `tests/validation/test_vg04_embree.py` + 48/48 GB-1 baseline accuracy checks, max `|Δt|/D = 7.54e-7`; commit `e4a2a7d`, SIM-20261207-002) |
| V-G-05 | GPU backend vs Embree / FP64 | Integration | Same FP32 inputs: OptiX 9.1, custom CUDA, and Vulkan vs FP64 reference across 4 scenes × 3 ray types | GB-1 A1 for robust rays; non-robust disagreement rate reported | **Passing:** 48/48 GB-1 accuracy workloads per GPU backend; max robust `|Δt|/D`: OptiX `1.03e-6`, CUDA `1.93e-6`, Vulkan `1.03e-6`; zero robust or non-robust disagreements in the recorded baselines (SIM-20261207-004/005, SIM-20261217-006) |
| V-G-06 | Numerical stress | Property | Grazing, thin slabs, offsets, self-intersection | Characterization: no gate | **Characterized for Embree + OptiX only** (SIM-20261207-003); custom CUDA and Vulkan remain untested for this full matrix |
| V-G-07 | Watertightness | Property | Rays from inside closed meshes through shared edges/vertices | Leak count = 0 for backends claiming watertightness; otherwise reported | **Embree + OptiX:** 0 leaks. **Custom CUDA:** about 9% box-edge leaks (Möller–Trumbore, not watertight). **Vulkan:** no dedicated V-G-07 run recorded |

**Tolerance rationale (A1, `|Δt| ≤ 1e-5·D` for FP32 backends):** FP32 unit roundoff is ≈6e-8;
intersection involves O(10) operations on coordinates of magnitude ≈`D`, giving expected errors of
order 1e-6·`D`. The 10× margin is provisional. V-G-06 shows grazing-angle errors can exceed this
for some inputs, so the robust/non-robust classification and grazing coverage remain limitations.

## 3. Validation matrix — propagation (M6–M8)

| ID | Component | Level | Reference / property | Metric and tolerance | Status |
|---|---|---|---|---|---|
| V-FS-01 | Free-space path | Analytic | Friis / FSPL; phase `−k d`; delay `d/c` | Rel. amplitude error ≤ 1e-12; phase error ≤ 1e-9 rad (FP64) | Planned |
| V-RF-01 | Fresnel reflection | Analytic/property | PEC limit; normal-incidence identity; Brewster zero of TM coefficient (lossless); `|Γ|→1` at grazing; lossless power balance | Abs. error ≤ 1e-12 | Planned |
| V-2R-01 | LOS + ground reflection | Analytic | Two-ray model with Fresnel ground coefficient | Complex field rel. error ≤ 1e-9 | Planned |
| V-IM-01 | Image-method path search | Analytic | Infinite plane, corner, parallel plates (closed-form image series) | Path lengths `|Δd| ≤ 1e-9 m`; correct path count per order | Planned |
| V-RC-01 | Reciprocity | Property | Swap Tx/Rx (same antennas) | Complex channel rel. diff ≤ 1e-12 | Planned |
| V-CV-01 | Reflection-order convergence | Convergence | Parallel plates, `|Γ|<1` | Monotone convergence of received power vs. max order; tail bound documented | Planned |
| V-TR-01 | Slab transmission | Analytic | Closed-form multilayer slab (Fabry–Pérot) | Complex coefficient abs. error ≤ 1e-12 | Planned (M7) |
| V-UTD-01 | Edge diffraction | Reference | Canonical half-plane/wedge exact solution; UTD continuity at shadow/reflection boundaries | Field error vs. exact (tolerance TBD from literature) | Planned (M7) |
| V-PO-01 | Polarization | Property | Basis orthonormality; co/cross-pol for canonical reflections | ≤ 1e-12 | Planned (M7) |
| V-MIMO-01 | MIMO `H(f)` | Analytic | Single-path plane-wave array response | Rel. error ≤ 1e-12 | Planned (M8) |
| V-E2E-01 | Street canyon end-to-end | End-to-end | Independent implementation (candidate: Sionna RT on CPU) or published data | TBD; reference choice is an open question | Planned |

Evidence for V-G-01…03: `pytest` on 2026-12-07 at commit `af4e3ae` (Windows 11 build 10.0.26300, CPython 3.12.10, numpy 2.5.5, pytest 9.2.0); full suite
147 passed; `ruff check` and `ruff format --check` clean. Tolerances were fixed in the test
modules before the first run; none were changed.

Evidence for V-G-04 and V-G-07 (Embree): `pytest` on 2026-12-07 at commit `e4a2a7d` (same host +
Embree 4.4.1, MSVC 19.44.35217 `/fp:precise`, nanobind 3.1.0, scikit-build-core 1.1.2); full
suite 175 passed, `ruff check` / `ruff format --check` clean; GB-1 baseline SIM-20261207-002
verified 48/48 accuracy workloads (max `|Δt|/D = 7.54e-7`, 0 disagreements on robust or
non-robust rays).

Evidence for V-G-05, V-G-06 (Embree + OptiX), and V-G-07 (OptiX): `pytest` on 2026-12-07 on
RTX 4050 Laptop (driver 591.86, CUDA 13.1.1, OptiX 9.1.0 ABI 118, `--optix-ir` without
`--use_fast_math`); 204 passed (`177` CPU + `27` GPU), `ruff` clean; GB-1 OptiX baseline
SIM-20261207-004 verified 48/48 accuracy workloads (`max |Δt|/D = 1.03e-6`, 0 disagreements).

Evidence for Vulkan M5: 14 backend unit tests and the full ray-query GB-1 baseline
SIM-20261217-006; 216/216 completed, 0 skipped, deterministic, and 48/48 A1 workloads passed
(`max |Δt|/D = 1.03e-6`). Both Vulkan query modes passed correctness tests; only `ray_query` has a
full performance baseline. The Vulkan validation-layer check was unavailable on this host.

The four recorded GB-1 datasets share 168 scene-scaling and ray-scaling workload keys with matching
scene/ray checksums. Embree has 264 total workloads because it also records an Embree packet study;
each GPU baseline has 216. The original run metadata marks the OptiX, CUDA, and Vulkan runs as
captured from dirty working trees; the published sanitized snapshots preserve this limitation.

FP64 tolerances above are for the reference implementation; GPU/FP32 ports get separately
justified tolerances when introduced.

## 4. Known coverage gaps

- No external end-to-end RF reference or measurement data has been selected (M6–M8).
- UTD tolerances and the lossy-wedge (heuristic) coefficient choice are not yet defined (M7).
- V-G-06 does not yet cover custom CUDA or Vulkan; V-G-07 has no dedicated Vulkan case.
- The Vulkan `ray_tracing_pipeline` mode has correctness coverage but no full performance baseline.
- All GPU framework measurements are from one NVIDIA RTX 4050 Laptop GPU; no AMD/Intel performance
  data is available, so this study does not substantiate cross-vendor speed claims.
- **The GB-1 robust/non-robust split ignores grazing incidence.** SIM-20261207-001: with
  FP32-quantized inputs, `|Δt|/D` ≈ 4e-6 at 1e-3 rad and 1e-4 at 1e-4 rad (plane not through
  the origin). That exceeds A1 (`1e-5·D`) on rays the edge-margin/gap criteria call robust. A
  grazing-aware classification remains a possible follow-up; no tolerance was changed for the
  recorded baselines.
- The FP64 reference is not watertight by construction (closed-triangle test on rounded
  barycentrics); V-G-07 is a backend characterization, not proof of exact edge ownership.
- CUDA wavefront scheduling remains a known correctness failure and is excluded from all accepted
  performance results.
