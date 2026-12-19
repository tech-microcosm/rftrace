# RFTrace — Project Definition

**Status:** see `docs/context.md`. Architecture below is **proposed** unless it appears as an
approved ADR in [`docs/decisions.md`](docs/decisions.md).

## 1. Vision

RFTrace is a scientific GPU-engineering project with two linked objectives:

- **A. Ray-tracing engineering.** Measure and explain the performance, precision, memory
  behaviour, scalability, and implementation cost of geometric ray tracing on Embree (CPU),
  NVIDIA OptiX, Vulkan Ray Tracing, and custom CUDA traversal.
- **B. Deterministic RF propagation.** Build, on top of that geometry layer, a validated
  geometry-based propagation engine: line of sight, specular reflection, transmission,
  edge diffraction (GTD/UTD), path loss, phase, delay, polarization, coverage maps, and
  complex (MIMO) channel matrices for realistic 3D environments.

The final objective is a technically credible, benchmarked, extensible engine — not an API demo.

## 2. Scope

In scope: synthetic and urban scenes; CPU and GPU geometry backends; ray-optical propagation
(GO/image method, SBR, UTD); complex path coefficients; channel impulse/frequency responses;
MIMO channel matrices `H(f)`; reproducible benchmarks and validation.

Out of scope (for now): full-wave solvers (FDTD/MoM), statistical channel generation (3GPP
TR 38.901 is used only as a *scenario and statistical reference*), beamforming/detection and
other communication algorithms (downstream consumers of `H`), multi-GPU execution, real-time
rendering.

## 3. Design principles

1. **Geometry acceleration is not physics.** Backends find ray–surface intersections. All
   reflection/transmission/diffraction/antenna/phase computation lives in backend-independent
   physics modules.
2. **Reference first.** A trusted CPU path (FP64 NumPy reference + Embree) precedes every GPU
   optimization; GPU results are compared against it on identical scenes and rays.
3. **Honest abstraction.** A minimal backend-neutral interface (build, closest-hit, any-hit,
   stats) plus explicit *capability descriptors*. Backend-specific features (OptiX programs,
   Vulkan ray queries, custom CUDA scheduling) stay reachable rather than hidden.
4. **Coherence is preserved.** Paths carry complex, polarimetric field information and their
   interaction sequence. Paths are never merged by position/direction/power alone.
5. **Measured, not claimed.** No performance claim without a repeatable benchmark; no physical
   claim without a passed validation case.

## 4. Proposed architecture

```text
            configs (TOML) ──► experiment runner / reporting (Python)
                                     │
   ┌──────────────┬─────────────────┼───────────────────┬──────────────────┐
   ▼              ▼                 ▼                   ▼                  ▼
 scene        rays/hits        path management     propagation physics   channel
 (geometry,   (backend-neutral  (image method,      (free space, Fresnel, (CIR/CFR,
 materials,   SoA batches,      SBR, refinement,    slab transmission,    antenna/polar.
 frames)      query types)      pruning, dedup)     UTD, antennas)        projection, H(f))
   │              │                 │
   └──────┬───────┘                 │ (intersection queries only)
          ▼                         ▼
   acceleration backends:  embree │ optix │ vulkan_rt │ cuda_custom   (C++/CUDA)
          ▲
   benchmarks & validation harness (timing, memory, metadata, cross-backend comparison)
```

| Module | Responsibility | Language (proposed) |
|---|---|---|
| `scene` | Indexed triangle meshes (canonical), optional analytic primitives, per-face material IDs, material table, local-origin coordinate frame, synthetic generators, loaders | Python (FP64 host data) |
| `rays` | `RayBatch` (SoA: origin, direction, `tmin`, `tmax`, id) and `HitBatch` (`t`, prim/geom id, barycentrics, normal); query types closest-hit / any-hit | Python + shared C++ header |
| `backends` | Build acceleration structures, run queries, report build/traversal/memory stats and capabilities | C++17 / CUDA / GLSL |
| `physics` | Pure, unit-tested coefficient functions: free space, Fresnel, slab transmission, UTD; FP64 reference | Python (NumPy) first; CUDA ports later |
| `paths` | Path search strategies, interaction-sequence records, termination/pruning/dedup policies | Python reference; GPU later |
| `channel` | Complex path gains → CIR/CFR, antenna patterns, polarization, MIMO `H(f)` | Python (NumPy) |
| `bench` / `validation` | Workload definitions, timers, environment capture, result schema, comparisons | Python + native timers |

Data contracts and intersection conventions of the geometry layer: [`docs/geometry.md`](docs/geometry.md).

Interchange format (ADR-009): NumPy arrays (`float32` for backend geometry/rays, `float64` for reference
and physics), passed zero-copy into native code. Native code performs its own timing so
Python overhead is excluded from kernel measurements.

### Precision policy (proposed)

- Backends trace in FP32 (RT hardware and Embree are FP32).
- Scenes are stored in FP64 relative to a local origin near the scene centre; FP32 copies are
  derived for backends. Geographic/UTM coordinates are never fed to FP32 traversal directly.
- Path geometry used for phase (`OPL`, delay) is recomputed in FP64 from refined interaction
  points. Rationale: at 1 km, FP32 spacing is ≈6.1e-5 m; at 28 GHz (λ≈10.7 mm) that is ≈0.036 rad
  per rounding step — unacceptable for coherent summation.

## 5. Backend assessment (native Windows, ADR-005/007; details in `docs/environment.md`)

| Backend | Availability on this machine | Effort | Role / order |
|---|---|---|---|
| Embree 4.4.1 (CPU) | Official Windows x64 release, fetched project-local | Low | M2 — trusted fast CPU reference; BVH builder for custom CUDA experiments |
| OptiX 9.1 | Officially supported by driver 591.86 (R590+ required) | Medium | M3 — first GPU backend; RT-core traversal |
| Custom CUDA | CUDA 13.1 U1 toolkit (to be installed) | High (BVH + traversal + robustness) | M4 — software traversal and scheduling (per-ray / wavefront) studies |
| Vulkan RT | NVIDIA ICD exposes KHR ray-tracing pipeline / ray query / acceleration structure | High (boilerplate, shaders, memory management) | M5 — cross-vendor comparison |

## 6. Repository structure (proposed; directories are created only when they receive content)

```text
rftrace/
├── src/rftrace/          # Python package: scene, rays, physics, paths, channel, bench, config
├── src/native/           # C++/CUDA: core/ (shared ray/hit ABI), embree/, cuda/, optix/, vulkan/
├── tests/{unit,integration,validation}/
├── benchmarks/           # Benchmark definitions (GB-1, ...) and runners
├── configs/              # Version-controlled experiment/benchmark configs (TOML)
├── docs/                 # Canonical docs, environment guide, models/ registry
├── scripts/              # Environment capture, SDK fetch scripts, probes (Windows-first)
├── data/reference/       # Small deterministic fixtures (committed); raw/processed ignored
├── third_party/          # Fetch scripts/checksums committed; downloads/ ignored
├── results/, artifacts/  # Generated outputs (git-ignored)
└── pyproject.toml, requirements/lock-*.txt
```

## 7. Open decisions

Resolved on 2026-12-06: environment (ADR-005), toolchain (ADR-006), backend order (ADR-007),
SDK acquisition (ADR-008), Python ↔ native boundary — nanobind + scikit-build-core (ADR-009),
units/coordinate/phase conventions (ADR-010), exact image method as Stage 2 reference
(ADR-011), TOML configs via `tomllib` (ADR-012).

No architectural decisions are currently open. Expected future decisions: external end-to-end
RF reference (V-E2E-01), ITU-R P.2040 revision to pin (M7), GPU BVH builder for M4.
