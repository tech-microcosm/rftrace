# Current Context

*Last updated: 2026-12-18*

## State

- **M0 (initialization)** — **complete** (2026-12-07). Windows `.venv` and lock file,
  Windows `check_env.py` with probes, `scripts/vsdev.py`, `scripts/fetch_third_party.py`
  (Embree 4.4.1 and OptiX headers 9.1.0 pinned by SHA-256), CUDA Toolkit 13.1 Update 1
  (`nvcc` V13.1.115) verified with MSVC 14.44 + CMake/Ninja, and ADR-009…012. All four
  probes (`cuda`, `optix`, `vulkan`, `embree`) pass.
- **M1 (geometry foundation)** — implemented and validated (commit `af4e3ae`):
  - `rftrace.scene`: `TriangleMesh` (FP64, validated, read-only), `Scene` (geom IDs, local
    origin, material table, FP32 `backend_arrays()`), generators `boxes`, `city`, `spheres`,
    `soup`.
  - `rftrace.rays`: `RayBatch`/`HitBatch` (SoA FP64) and the `coherent`, `point_source`
    (Fibonacci), and `incoherent` generators.
  - `rftrace.reference`: FP64 brute-force Möller–Trumbore (two-sided, closest/any hit,
    robustness data, memory-budget chunking, ≈7e6 pairs/s), plus analytic `ray_sphere` and
    `ray_aabb`.
  - `rftrace.util`: canonical array SHA-256 and the seeded RNG.
  - Contracts and conventions: `docs/geometry.md`.
- **M2 (Embree CPU backend + GB-1 harness)** — **complete** (2026-12-07, `e4a2a7d`,
  SIM-20261207-002):
  - Build system: `scikit-build-core==1.1.2` + `nanobind==3.1.0` (ADR-009), `CMakeLists.txt`,
    `CMakePresets.json` (`build/<preset>`). Editable install via `scripts/vsdev.py`.
  - Native C++17 (`src/native/`): shared core (`types.hpp`, persistent dynamic-chunk
    `thread_pool.hpp`) and Embree 4.4.1 backend (`embree_backend.*`, `bindings.cpp` →
    `rftrace._embree`), supporting two-sided closest/any hit, `RTC_SCENE_FLAG_ROBUST`,
    single-ray and 8-wide AVX2 packets, memory-monitor byte tracking, and `steady_clock` timing.
  - Python layers: `rftrace.backends` (`RayTracingBackend`, `EmbreeBackend`, memory-budget
    batching), `rftrace.bench` (accuracy comparison, timing stats, Windows RSS capture, TOML
    config loader, GB-1 runner), and `rftrace.viz` (interactive 3D Plotly WebGL HTML, Wavefront
    OBJ, and pinhole camera PNG via `scripts/visualize.py`).
  - Validation & baseline: V-G-04 Passing, V-G-07 Embree watertightness Passing (0 leaks);
    264-workload Embree GB-1 baseline completed up to 10M triangles and 10M rays (`SIM-20261207-002`).
- **M3 (OptiX 9.1 GPU backend)** — **complete** (2026-12-07, `SIM-20261207-003/004`):
  - Native CUDA/OptiX (`src/native/optix/`, `src/native/core/bindings.cpp` → `rftrace._core` +
    `rftrace._optix`): `--optix-ir` embedded closest-hit and occlusion pipelines (no
    `--use_fast_math`), compacted two-sided triangle GAS, TDR-safe `≤ 500k`-ray launch batching,
    `cudaEventElapsedTime` kernel/H2D/D2H timing, and VRAM budget guards.
  - Python wrapper `rftrace.backends.OptiXBackend` (`get_backend("optix")`), GB-1 runner GPU
    metrics support, and `configs/benchmarks/gb1_optix_{smoke,baseline}.toml`.
  - Validation & baseline: 204 tests passing (`177` CPU + `27` GPU), V-G-05 Passing, V-G-07
    OptiX Passing (0 leaks), V-G-06 Embree/OptiX numerical stress characterized; 216-workload
    GPU GB-1 baseline completed up to 10M triangles / 10M rays (48/48 A1 pass, max
    `|Δt|/D = 1.03e-6`, peak traversal 3.65 Grays/s, max resident VRAM 583 MiB).
- **M4 (custom CUDA traversal)** — **complete** (2026-12-07, `SIM-20261207-005`): custom CUDA
  software traversal (per-ray megakernel, two-sided FP32 Möller–Trumbore) with Embree `rtcBuildBVH`
  export and a GPU Morton-sorted median-split LBVH; 216-workload GB-1 baseline (48/48 A1 pass). The
  wavefront scheduler is implemented but has a known concurrency bug (deferred; per-ray validated).
- **M5 (Vulkan RT)** — **complete** (`SIM-20261217-006`, optimized code committed as `a707dc8`):
  `VK_KHR_ray_query` compute and `VK_KHR_ray_tracing_pipeline` modes; DEVICE_LOCAL ray and geometry
  buffers with host-visible staging; 216-workload ray-query baseline, deterministic with 48/48 A1
  accuracy checks passing. The full performance baseline measures `ray_query`; the pipeline mode
  has correctness coverage, not a separate full performance sweep.
- **Four-backend comparison** — complete for geometry traversal. Embree, OptiX, custom CUDA, and
  Vulkan share 168 matched scene/ray/query workloads with identical scene and ray checksums. Each
  baseline passed 48/48 A1 workloads; Embree ran 264 total workloads (including a packet study) and
  each GPU backend ran 216. The comparison DOCX and sanitized snapshots are in `docs/reports/` and
  `data/benchmarks/`.
- **RF propagation (M6–M8)** — not implemented. This work measures geometry traversal only; it does
  not validate free-space loss, reflection, diffraction, transmission, or MIMO channel models.

## Environment summary

- Windows 11 Pro 26H2 (10.0.26300), i7-13620H, 64 GiB RAM.
- VS 2022 17.14.16 (MSVC 14.44.35207), Windows SDK 10.0.26100, CMake 3.31.6 and Ninja 1.12.1
  (Build Tools), Python 3.12.10, Git 2.53.
- RTX 4050 Laptop (6 GiB, CC 8.9), driver 591.86 (CUDA ≤ 13.1). CUDA Toolkit 13.1.1
  (`nvcc` V13.1.115), Nsight Systems 2025.5.2, Nsight Compute 2025.4.1. All four probes
  pass: CUDA (`-arch=sm_89` round trip), OptiX (9.1 / ABI 118, RT-core v30, 1-tri GAS),
  Vulkan KHR RT, Embree 4.4.1.
- Details: `docs/environment.md`.

## Open issues

- The CUDA wavefront scheduler remains incorrect under concurrency and is documented as an expected
  failure; only the per-ray scheduler is included in the performance comparison.
- V-G-06 stress characterization currently covers Embree and OptiX, not custom CUDA or Vulkan.
  Vulkan has no dedicated V-G-07 watertightness run; the backend capability flag is not a substitute
  for that test.
- The full Vulkan performance sweep uses `ray_query`; the `ray_tracing_pipeline` path has not had a
  full baseline sweep. Cross-vendor performance has not been measured.
- Baseline JSON metadata records dirty working trees for OptiX, CUDA, and Vulkan. The published
  snapshots preserve those flags rather than implying clean, exactly pinned runs.
- The geometry backend study is not an end-to-end RF propagation validation; see the planned M6–M8
  work in `ROADMAP.md`.

## Next

- Publish the geometry traversal comparison with the limitations in `docs/reports/README.md`.
- Continue with M6 when RF propagation physics work is selected.
