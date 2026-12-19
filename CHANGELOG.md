# Changelog

All notable completed changes. Format loosely follows Keep a Changelog; versions follow SemVer
once a first release is tagged.

## [Unreleased]

### Added — four-backend geometry comparison and publication data
- `docs/reports/geometry-backend-comparison.docx`: matched GB-1 comparison across Embree, OptiX,
  custom CUDA, and Vulkan RT, with trajectory imagery, traversal/end-to-end metrics, accuracy,
  CV warnings, and scope/provenance limitations.
- `data/benchmarks/gb1_*_baseline.json.gz`: sanitized snapshots retaining workload data and
  original run metadata; `scripts/publish_benchmark_data.py` regenerates them from local captures.
- `scripts/make_comparison_report.py` generates the report; `scripts/make_report.py` remains the
  short compatibility entry point.
- Added the MIT project license. Third-party SDK and dependency terms remain separate.
- Refreshed README, context, benchmark methodology, validation status, and M5 simulation-journal
  details to distinguish geometry traversal from future RF physics work.

### Added — M5 Vulkan ray-tracing backend (2026-12-17)
- `third_party/manifest.json` + `scripts/fetch_third_party.py`: pin `vulkan-headers` 1.4.370.0
  (Khronos, Apache-2.0) and `dxc` v1.10.2611 (DirectX Shader Compiler, LLVM/Apache-2.0) project-local.
- `src/native/vulkan/` (`vulkan_backend.*`, `bindings.cpp` -> `rftrace._vulkan`,
  `shaders/rayquery.hlsl`, `shaders/raytrace.hlsl`): native Vulkan 1.3 backend with dynamic entry-point
  loading (`VK_NO_PROTOTYPES`), two-sided FP32 triangle BLAS + single-instance identity TLAS, and two
  query paths: `VK_KHR_ray_query` inline compute (closest + any via push-constant) and
  `VK_KHR_ray_tracing_pipeline` (rgen/chs/miss + SBT). DEVICE_LOCAL geometry and ray buffers via
  host-visible staging copies, aligned build scratch, and `vk` timestamp-query traversal timing.
- `src/rftrace/backends/vulkan.py` (`VulkanBackend`, `get_backend("vulkan")`),
  `configs/benchmarks/gb1_vulkan_{smoke,baseline}.toml`, `tests/unit/test_vulkan_backend.py` (14).
- CMake: dxc HLSL->SPIR-V (cs_6_0/lib_6_5) embedded via `cmake/bin_to_header.cmake` (namespace
  `rftrace_vulkan`); `rftrace_vulkan_core` + `_vulkan` module.
- GB-1 baseline: 216/216 workloads, deterministic, 48/48 A1 accuracy (SIM-20261217-006).

### Added — M4 custom CUDA traversal backend (2026-12-07)
- `src/native/cuda/` (`bvh.h`, `device/kernels.cu`, `cuda_backend.*`, `bindings.cpp` -> `rftrace._cuda`):
  custom CUDA software BVH traversal (two-sided FP32 Möller-Trumbore, 32-byte linear nodes), two BVH
  sources (Embree `rtcBuildBVH` SAH export and a GPU Morton-sorted median-split LBVH with radix sort),
  per-ray megakernel (validated) and wavefront global-work-queue (implemented, known hit-drop bug).
- `src/rftrace/backends/cuda.py` (`CudaBackend`, `get_backend("cuda")`), GB-1 runner GPU support,
  `configs/benchmarks/gb1_cuda_{smoke,baseline}.toml`, `tests/unit/test_cuda_backend.py` (13 pass + 2 xfail).
- CMake: CUDA 13.1 language + `_cuda` module; `scripts/vsdev.py` sets `CUDA_PATH_V13_1` for MSBuild.
- Baseline: SIM-20261207-005 (216 workloads, 48/48 A1 pass).

### Added — M3 NVIDIA OptiX 9.1 GPU backend (2026-12-07)
- `src/native/core/bindings.cpp` (`rftrace._core`): shared nanobind module registering
  `Capabilities`, `BuildStats`, and `QueryStats` once across all native backend extensions.
- `src/native/optix/` (`params.hpp`, `optix_programs.cu`, `optix_backend.*`, `bindings.cpp` →
  `rftrace._optix`) + `cmake/bin_to_header.cmake`: compiles closest-hit (5 payload registers) and
  occlusion any-hit (1 payload register, `TERMINATE_ON_FIRST_HIT` + `DISABLE_CLOSESTHIT`) to
  embedded `--optix-ir` (no `--use_fast_math`), builds compacted two-sided triangle GAS, batches
  launches under `max_rays_per_launch` and `ray_budget_bytes` for WDDM TDR safety, and records
  GPU traversal/H2D/D2H (`cudaEventElapsedTime`) alongside end-to-end time.
- `src/rftrace/backends/optix.py` (`OptiXBackend`, registered in `get_backend("optix")`), GPU
  stats/memory support in `src/rftrace/bench/gb1.py`, `--backend optix` in `scripts/visualize.py`,
  and `configs/benchmarks/gb1_optix_{smoke,baseline}.toml`.
- Tests: `tests/unit/test_optix_backend.py` (10), `tests/validation/test_vg05_optix.py` (14:
  V-G-05 Passing + V-G-07 OptiX watertightness), `tests/validation/test_vg06_backends.py` (3:
  V-G-06 Embree + OptiX grazing, thin-slab, offset, and self-intersection characterization).
- Baselines recorded in `docs/simulation-journal.md` (`SIM-20261207-003` and `SIM-20261207-004`:
  216 GPU GB-1 workloads up to 10M triangles / 10M rays, 48/48 A1 pass).

### Added — Visualization utility
- `src/rftrace/viz/` (`export_plotly_html` using `plotly==7.2.0` / `narwhals==2.29.0` for
  standalone interactive WebGL 3D HTML; zero-dependency `export_obj` Wavefront `.obj`/`.mtl`
  and `render_camera_png` pinhole rasterizer), CLI `scripts/visualize.py`, and
  `tests/unit/test_viz.py`; optional `[project.optional-dependencies] viz` in `pyproject.toml`.

### Added — M2 Embree CPU backend and GB-1 harness (2026-12-07)
- Native build system (ADR-009): `[build-system]` in `pyproject.toml` (`scikit-build-core==1.1.2`,
  `nanobind==3.1.0`), `CMakeLists.txt`, `CMakePresets.json` (`win-release`/`win-debug` with
  Ninja + MSVC 14.44), updated `requirements/lock-windows-py312.txt`.
- `src/native/core/` (`types.hpp`, persistent dynamic-chunk `thread_pool.hpp`) and
  `src/native/embree/` (`embree_backend.*`, `bindings.cpp` → `rftrace._embree`): Embree 4.4.1
  two-sided closest/any hit, `RTC_SCENE_FLAG_ROBUST`, single-ray and 8-wide AVX2 packets,
  memory-monitor byte tracking, and native `std::chrono::steady_clock` timing.
- `src/rftrace/backends/`: backend-neutral `RayTracingBackend`, capability/stats dataclasses,
  `EmbreeBackend` wrapper with Windows DLL discovery and memory-budget ray batching.
- `src/rftrace/bench/`, `benchmarks/gb1.py`, `configs/benchmarks/gb1_embree_{smoke,baseline}.toml`:
  TOML-driven GB-1 harness with A1–A5 checks, Windows x64 RSS capture, and full provenance JSON.
- Tests: `tests/unit/test_embree_backend.py` (10), `tests/unit/test_bench_harness.py` (4),
  `tests/validation/test_vg04_embree.py` (14: V-G-04 Passing + V-G-07 Embree watertightness).
- Baseline recorded in `docs/simulation-journal.md` (SIM-20261207-002: 264 workloads up to 10M
  triangles / 10M rays, 48/48 A1 pass).

### Added — M1 geometry foundation (2026-12-07)
- `src/rftrace` package (no build backend yet; pytest `pythonpath = ["src"]`):
  `scene` (`TriangleMesh`, `Scene`, `boxes`/`city`/`spheres`/`soup` generators),
  `rays` (`RayBatch`, `HitBatch`, `coherent`/`point_source`/`incoherent`), `reference` (FP64
  brute-force Möller–Trumbore with robustness data; analytic ray–sphere and ray–AABB),
  `util` (canonical array SHA-256, seeded RNG).
- Tests: 54 unit tests (validation, determinism, exact counts, closed/outward topology, ray
  generators, checksum pins) and 93 validation tests (V-G-01…03 Passing; non-gating V-G-06
  characterization, SIM-20261207-001).
- `docs/geometry.md`: data contracts and intersection conventions.
- ADR-009…012: nanobind + scikit-build-core, conventions, image method, TOML configs.

### Removed
- `requirements/lock-linux-py312.txt` (retired WSL environment, ADR-005).

### Changed
- M0 closed: CUDA Toolkit 13.1 Update 1 (`nvcc` V13.1.115), Nsight Systems 2025.5.2, and
  Nsight Compute 2025.4.1 verified with MSVC 14.44 and CMake/Ninja; `cuda_probe` and
  `optix_probe` (OptiX 9.1 / ABI 118, RT-core v30, 1-triangle GAS build) pass.
- `docs/environment.md`: verified Windows values (RAM corrected from ≈32 to 64 GiB), CUDA
  13.1 U1 install instructions and verification results, Vulkan device enumeration notes.
- Development environment moved to native Windows 11 (ADR-005); ADR-001 superseded.
  Toolchain, backend order, and SDK acquisition recorded (ADR-006…008). Docs updated accordingly.
- Engineering standards renamed to `master_rules.md` / `protocols.md` (content unchanged, v1.3.0).

### Added
- `scripts/check_env.py` ported to native Windows (schema v2): registry/ctypes host info (RAM,
  power source/plan, HAGS, TDR, long paths), vswhere-based MSVC/SDK/CMake/Ninja detection, CUDA via
  `CUDA_PATH`, extended `nvidia-smi` query, DriverStore `nvoptix.dll` entry-point check, Vulkan ICD
  registry scan. `--probes` builds CUDA, Vulkan (`vk_probe.c`, new `_WIN32` loader path), OptiX
  (`optix_probe.cpp`, new), and Embree (`embree_probe.cpp`, new) probes in a temporary directory.
- `scripts/vsdev.py`: runs commands in a VS 2022 x64 developer environment (child process only).
- `scripts/fetch_third_party.py` + `third_party/manifest.json`: pinned Embree 4.4.1 and OptiX
  headers 9.1.0 with recorded SHA-256 (Embree cross-checked against the GitHub release digest) and
  verified license files.
- Windows `.venv` (CPython 3.12.10) and `requirements/lock-windows-py312.txt` (adds `colorama`,
  a Windows-only pytest dependency); pytest `pythonpath = ["src"]` for the src layout.
- `.gitattributes` for line-ending normalization; `prompt.txt` handoff for the Windows session.
- Project initialization: canonical documentation (`PROJECT.md`, `ROADMAP.md`, `docs/*`),
  model registry skeleton (`docs/models/`), validation plan, GB-1 benchmark definition.
- Project-local Python environment specification (`pyproject.toml`): numpy 2.5.5,
  pytest 9.2.0, ruff 0.17.6.
- `scripts/check_env.py` environment capture with CUDA and Vulkan probes (`scripts/probes/`).
