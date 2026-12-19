# Roadmap

Active and planned work only. Completed items move to `CHANGELOG.md`.
Milestones after M1 are **proposed**; each starts only after explicit approval.

## M0 — Project initialization  ·  **complete** (2026-12-07; see CHANGELOG)

- [x] Environment inspection (WSL2 and native Windows) and GPU ray-tracing compatibility assessment
- [x] Project-local `.venv`, pinned baseline dependencies, environment probe
- [x] Canonical documentation skeleton, model registry, validation plan, GB-1 definition
- [x] Decision to develop natively on Windows (ADR-005–008)
- [x] Windows `.venv` + `requirements/lock-windows-py312.txt`; remove Linux lock
- [x] Port `scripts/check_env.py` and probes to Windows (CUDA, Vulkan RT, OptiX, Embree probes)
- [x] CUDA Toolkit 13.1 Update 1 installed (user) and verified with MSVC 14.44 + CMake/Ninja (`cuda_probe`, OptiX probe OK)
- [x] `scripts/fetch_third_party.py`: Embree 4.4.1 + OptiX headers v9.1.0, SHA-256 pinned (Embree & OptiX probes OK)
- [x] Remaining open decisions in `PROJECT.md` §7 confirmed → ADR-009…012

## M1 — Geometry foundation (CPU, Python)  ·  **complete** (2026-12-07, `af4e3ae`; see CHANGELOG)

- Follow-up: a grazing-incidence criterion for the GB-1 robust/non-robust split (decide before V-G-04).

## M2 — Embree CPU backend + GB-1 harness  ·  **complete** (2026-12-07, `e4a2a7d`; SIM-20261207-002)

- Native build (`scikit-build-core` 1.1.2 + `nanobind` 3.1.0, `CMakePresets.json`), Embree 4.4.1
  backend (`closest`/`any`, `packet_size` 1 and 8, memory monitor, `steady_clock`), GB-1 harness
  and TOML configs, V-G-04 Passing, 264-workload baseline recorded.

## M3 — OptiX backend (first GPU backend)  ·  **complete** (2026-12-07; SIM-20261207-003, SIM-20261207-004)

- OptiX 9.1.0 (`--optix-ir`, compacted two-sided triangle GAS, closest/any-hit pipelines, TDR-safe
  `≤ 500k`-ray sub-batching, `cudaEventElapsedTime` + E2E timing, VRAM checks). V-G-05 & V-G-07
  Passing; 216-workload GPU GB-1 baseline recorded.

## M4 — Custom CUDA traversal and scheduling studies  ·  **complete** (2026-12-07; SIM-20261207-005)

- Custom CUDA software traversal (two-sided FP32 Möller-Trumbore, 32-byte linear BVH), two BVH sources
  (Embree `rtcBuildBVH` export and GPU Morton-sorted median-split LBVH), per-ray megakernel (validated)
  and wavefront queue (implemented, known hit-drop bug deferred). 216-workload GB-1 baseline recorded.

## M5 — Vulkan RT backend  ·  **complete** (2026-12-17; SIM-20261217-006)

- Ray-query compute path first (closest to the OptiX/CUDA workloads), ray-tracing pipeline second.

## M6 — RF reference engine, Stage 2 (CPU, FP64)  ·  depends on M1 (can run parallel to M3–M5)

- Conventions ADR; free-space and Fresnel-reflection models; exact image-method path search.
- UMi-inspired street canyon (one BS, receivers along the street, buildings + ground), 3.5 GHz,
  LOS + specular reflections up to configurable order.
- **Exit:** validation cases V-FS-*, V-RF-*, V-2R-*, V-IM-* pass (`docs/validation-plan.md`).

## M7 — RF extensions, Stage 3  ·  depends on M6 (GPU parts on M3)

- 28 GHz; ITU-R P.2040 material parameters; slab transmission; UTD edge diffraction; antenna
  patterns and polarization; coverage maps; multiple Tx/Rx.
- SBR candidate search on GPU + exact refinement; path-growth/pruning study.

## M8 — MIMO channel computation, Stage 4  ·  depends on M7

- Tx/Rx arrays; per-element-pair coherent sums `h_ij(f) = Σ_p a_ij,p(f) exp(-j2πf τ_ij,p)`;
  `H(f)` export for downstream (beamforming stays out of the engine).

## Dependency graph

```text
M0 → M1 → M2 → M3 → M4
           │     └──→ M7 → M8
           ├──→ M5
     M1 → M6 ──────→ M7
```
