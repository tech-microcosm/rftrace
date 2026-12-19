# Infrastructure Journal

Chronological record of significant engineering events. Detailed rationale for lasting
decisions lives in `docs/decisions.md`.

## 2026-12-06 23:20 CST — Project start and environment assessment

- **Type:** investigation | tooling
- **Context:** New repository containing only the engineering standards (v1.3.0). Project
  Initialization protocol executed.
- **Action/decision:** Inspected host, toolchain, GPU, and ray-tracing runtimes; created
  `.venv/` (Python 3.12.3) with numpy 2.5.5, pytest 9.2.0, ruff 0.17.6 (all releases ≥7 days
  old); added `scripts/check_env.py` and C/CUDA probes; created canonical documents.
- **Alternatives and tradeoffs:** `uv` is available on the host but the standards prescribe
  `python -m venv` + pip; pip + `pip freeze` lock adopted.
- **Evidence/result:**
  - CUDA 12.6 toolkit + driver 591.86: device query and kernel round trip succeed (CC 8.9, 6140 MiB).
  - OptiX: `/usr/lib/wsl/lib/libnvoptix.so.1` is a DXCore loader shim; `dlsym("optixQueryFunctionTable")`
    fails (`LD_DEBUG=libs` confirms). Consistent with NVIDIA's statement that OptiX is not
    officially supported in WSL2; an unofficial driver-store workaround exists.
  - Vulkan in WSL: only Mesa llvmpipe is enumerated (CPU), although it exposes KHR RT extensions.
  - Vulkan on native Windows: NVIDIA ICD exposes `VK_KHR_ray_tracing_pipeline`/`ray_query`/`acceleration_structure`.
  - Hazard: `libnvidia-compute-535/580` installed in WSL provide a native `libcuda.so`; masked by
    loader order today.
- **Consequences/risks:** In WSL, only custom CUDA is a GPU backend available without system
  changes. First-GPU-backend choice requires a user decision.
- **References:** `docs/environment.md`, `PROJECT.md` §5 and §7.
- **Next action:** Obtain approval for open decisions; then start M1.

## 2026-12-06 23:55 CST — Move to native Windows development

- **Type:** decision | tooling
- **Context:** WSL2 cannot run OptiX (officially) or Vulkan RT on the GPU; the project's
  objective requires comparing all four backends.
- **Action/decision:** User approved native Windows 11 as the sole environment (ADR-005), the
  MSVC + CMake/Ninja + CUDA 13.1 U1 toolchain (ADR-006), backend order Embree → OptiX → CUDA →
  Vulkan (ADR-007), and project-local pinned Embree 4.4.1 / OptiX headers 9.1.0 (ADR-008).
  Repository cloned (git bundle, full history) from the WSL repository into the native
  Windows repository. Standards files renamed to `master_rules.md` / `protocols.md`;
  `.gitattributes` added.
- **Alternatives and tradeoffs:** Unofficial OptiX-on-WSL workaround (driver-store
  modification, NVIDIA warns of instability); hybrid Windows+WSL (two environments to maintain).
  Linux support deferred, not abandoned.
- **Evidence/result:** Windows inspection: VS 2022 17.14 (MSVC 14.44.35207) Community + Build
  Tools, Windows SDK 10.0.26100, CMake 3.31.6 + Ninja 1.12.1 bundled with Build Tools, Python
  3.12.10, Git 2.53 (system `core.autocrlf=true`), `LongPathsEnabled=0`, no CUDA toolkit, no
  Vulkan SDK. CUDA 13.1 installation guide lists VS 2022 17.x as supported. OptiX 9.1 release
  notes require driver R590+.
- **Consequences/risks:** New Windows hazards (TDR watchdog, WDDM timing, MAX_PATH, CRLF,
  execution policy) documented in `docs/environment.md` §4. `check_env.py` must be ported.
- **References:** ADR-005…008, `docs/environment.md`.
- **Next action:** Windows-native session executes `prompt.txt` (environment completion, then M1).

## 2026-12-07 00:45 CST — Windows migration (M0) completed except the CUDA toolkit

- **Type:** tooling | decision
- **Context:** Phase A of the Windows handoff (`prompt.txt`).
- **Action/decision:** Created the Windows `.venv` (CPython 3.12.10) and
  `requirements/lock-windows-py312.txt`. The lock adds `colorama`, a Windows-only pytest
  dependency. Removed the Linux lock. Ported `check_env.py` to Windows (registry/ctypes;
  schema v2, same top-level keys) and added `scripts/vsdev.py`, which applies the VS developer
  environment to child processes only and leaves PATH untouched. Added the Vulkan `_WIN32`
  loader path and new OptiX and Embree probes. Added `fetch_third_party.py` with a committed
  manifest (hash recorded on the first fetch, enforced afterwards; license files hashed). The
  user approved ADR-009…012.
- **Alternatives and tradeoffs:** I did not upgrade pip, so no unvetted pip release enters
  the venv. GitHub tag archives (OptiX headers) have no upstream digest, so the first-fetch
  hash is trusted on first use. CUDA can be installed silently (`-s` with an explicit
  subpackage list), which guarantees no driver component; the GUI Custom install is the
  alternative.
- **Evidence/result:**
  - Embree: the archive SHA-256 equals the GitHub release digest. The probe reports version
    40401, hit t = 0.99999994 (FP32), prim 0, uv 0.25/0.25, and the miss ray misses.
  - Vulkan: the NVIDIA ICD has all three KHR RT extensions, and the device list matches
    `vulkaninfo --summary`.
  - OptiX: `nvoptix.dll` (DriverStore) exports `optixQueryFunctionTable`.
  - CUDA 13.1.1 installer: MD5 matches NVIDIA's published value.
  - Discoveries: host RAM is 64 GiB, not ≈32 GiB as documented. The loader enumerates five
    Vulkan devices, including Mesa Dozen layers over D3D12. The process default encoding is
    cp1252, so scripts must read and write text files as UTF-8 explicitly.
- **Consequences/risks:** M0 cannot close until the user installs CUDA. The OptiX probe needs
  `cuda.h`/cudart. M2 (Embree) does not depend on CUDA.
- **References:** commits `2923f4a`, `472b2f3`, `eb9620f`; ADR-009…012; `docs/environment.md`.
- **Next action:** The user installs CUDA 13.1 U1. Then run `check_env.py --probes` and record
  the results.

## 2026-12-07 01:15 CST — M1 geometry foundation complete

- **Type:** milestone | implementation
- **Context:** All backends (M2–M5) need a trusted FP64 reference and deterministic workloads.
- **Action/decision:** Implemented the scene/ray data model, generators, the FP64
  brute-force intersector, analytic references, and checksums (`docs/geometry.md`).
  Justified deviations from the proposed layout:
  - `city` buildings have 10 triangles, because the bottom face would be coplanar with the
    ground and create exact closest-hit ties.
  - Generators emit one geometry per logical group, not per box, so that 1e6 geometries
    don't distort backend builds.
  - FP32 indices are `uint32`, to match Embree and OptiX.
  - `make_rng` lives in `util/rng.py`, so that `rays` does not depend on `scene`.
- **Alternatives and tradeoffs:** I chose pure NumPy brute force (≈7e6 pairs/s) over a CPU
  BVH. Simplicity is worth more for a reference, and Embree becomes the fast CPU path in M2.
  On a closed-triangle test with an FP64 parallel threshold of `1e-14·|e1||e2|`, the
  reference is not watertight. That is documented, and such rays are flagged through the edge
  margin.
- **Evidence/result:** 147 tests pass, and ruff is clean. V-G-01…03 are Passing (commit
  `af4e3ae`). SIM-20261207-001 shows FP32-quantized inputs failing A1-level accuracy at
  grazing angles ≲1e-3 rad. It also quantifies large-offset FP32 error (5.9e-2 m at 1000 km),
  which confirms the local-origin policy.
- **Consequences/risks:** The GB-1 non-robust definition needs a grazing criterion
  (validation plan §4).
- **References:** `af4e3ae`; `docs/geometry.md`; `docs/validation-plan.md`; SIM-20261207-001.
- **Next action:** Approval for M2 (Embree backend + GB-1 harness).

## 2026-12-07 01:35 CST — CUDA 13.1 U1 and OptiX 9.1 verified; M0 complete

- **Type:** milestone | tooling
- **Context:** Final remaining item of M0 (ADR-006/008): verify user-installed CUDA Toolkit
  13.1 Update 1 with MSVC 14.44, CMake/Ninja, and the OptiX 9.1 runtime probe.
- **Action/decision:** Ran `scripts/check_env.py --probes --json results/env.json` and an
  ephemeral CMake 3.31.6 + Ninja 1.12.1 + MSVC 14.44 + nvcc 13.1.115 build of `cuda_probe.cu`.
  Closed M0 in `ROADMAP.md`, `docs/environment.md`, `docs/context.md`, and `CHANGELOG.md`.
- **Alternatives and tradeoffs:** None; verified against the exact versions pinned in ADR-006
  and ADR-008.
- **Evidence/result:**
  - `CUDA_PATH` (machine env): `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1`.
  - `cuda_toolkit_version`: `13.1.1`; `nvcc`: release 13.1, `V13.1.115`.
  - Display driver unchanged at `591.86` (driver API 13010, runtime 13010).
  - Nsight Systems 2025.5.2 and Nsight Compute 2025.4.1 installed.
  - `cuda_probe.cu` (`-arch=sm_89`, direct `nvcc` and CMake+Ninja): `cuda.kernel_roundtrip=ok`.
  - `optix_probe.cpp` (OptiX 9.1.0 headers, ABI 118): `optix.init=ok`, `optix.rtcore_version=30`,
    1-triangle GAS built (`gas_output_bytes=2304`, `gas_temp_bytes=1920`, handle non-zero),
    `optix.result=ok`.
  - Vulkan and Embree probes continue to pass (`nvidia_rt_extensions_ok=true`, Embree 40401 `ok`).
- **Consequences/risks:** All four target runtimes (Embree, OptiX, CUDA, Vulkan RT) are now
  verified on native Windows 11 in one environment. Note that shells opened prior to the CUDA
  install do not inherit `CUDA_PATH` in their process env; `check_env.py` reads the machine
  registry key as fallback.
- **References:** ADR-005…008, `docs/environment.md`, `results/env.json` (git-ignored).
- **Next action:** Obtain user approval for M2 (Embree backend + GB-1 harness) and the proposed
  GB-1 grazing-incidence robustness criterion.

## 2026-12-07 02:15 CST — M2 Embree CPU backend and GB-1 harness complete

- **Type:** milestone | implementation
- **Context:** Establish the first compiled geometry backend (Embree 4.4.1, ADR-007) via
  `nanobind` + `scikit-build-core` (ADR-009) and the reusable GB-1 benchmark harness.
- **Action/decision:**
  - Pinned `scikit-build-core==1.1.2` (34 d old) and `nanobind==3.1.0` (79 d old); added
    `CMakeLists.txt` (MSVC `/W4 /WX /fp:precise`, never `/fp:fast`) and `CMakePresets.json`.
  - Implemented `src/native/core/` (`types.hpp`, persistent dynamic-chunk `ThreadPool` to handle
    hybrid P+E cores without per-call OS thread creation overhead) and `src/native/embree/`
    (`EmbreeBackend` with `rtcSetNewGeometryBuffer` copy for Embree's 16-byte vertex-padding
    safety, `rtcSetDeviceMemoryMonitorFunction` for exact BVH byte accounting, single-ray and
    8-wide AVX2 packets, and `std::chrono::steady_clock` native timing).
  - Implemented `src/rftrace/backends/` (zero-copy `nb::ndarray`, Windows `os.add_dll_directory`
    loading from `third_party/downloads/embree-4.4.1/bin`, memory-budget ray batching) and
    `src/rftrace/bench/` + `benchmarks/gb1.py` + TOML configs (`tomllib`, ADR-012).
- **Alternatives and tradeoffs:** Copied vertices/indices into Embree-managed buffers instead
  of `rtcSetSharedGeometryBuffer` so callers never face Embree's 16-byte tail-padding UB and
  Python arrays can be freed after `build()`. Timed buffer copy as `upload_time_s` for parity
  with GPU H2D upload. Kept `editable.rebuild = false` so plain `pytest` works outside
  `vsdev.py`.
- **Evidence/result:**
  - Both `pip install --no-build-isolation --no-deps -e .` and `cmake --preset win-release`
    compile cleanly with zero warnings.
  - 175/175 pytest tests pass (including V-G-04 and V-G-07 Embree watertightness); ruff clean.
  - First baseline run caught two harness bugs: missing 64-bit `ctypes` `argtypes`/`restype`
    on `GetCurrentProcess`/`GetProcessMemoryInfo` (fixed, now reports 4.89 GiB peak RSS), and
    `city(10000)` producing 10002 triangles missing the `<= 10000` accuracy gate (fixed to gate
    on `target_triangles`).
  - Clean baseline SIM-20261207-002 (commit `e4a2a7d`): 264/264 workloads completed up to 10M
    triangles and 10M rays, 48/48 A1 accuracy passed (max `|Δt|/D = 7.54e-7`), 100 %
    deterministic, AVX2 `p8` speedup 1.59×–2.59× on coherent rays (603 Mrays/s on `city any`).
- **Consequences/risks:** WDDM/Windows laptop scheduler noise causes `CV > 5 %` on sub-10 ms
  runs and occasional single-sample spikes on longer runs; `IQR/median` and cross-group median
  repeatability (1–2 %) remain tight. All future backends (M3–M5) will reuse `src/native/core/`,
  `src/rftrace/backends/base.py`, and `src/rftrace/bench/`.
- **References:** commits `46e0335`, `e4a2a7d`; ADR-007, ADR-009, ADR-012; SIM-20261207-002.
- **Next action:** Obtain user approval before starting M3 (OptiX 9.1 GPU backend) or M6.

## 2026-12-07 03:05 CST — M3 NVIDIA OptiX 9.1 GPU backend complete

- **Type:** milestone | implementation
- **Context:** Implement the first GPU ray-tracing backend (OptiX 9.1.0, ADR-007) with
  CMake/CUDA 13.1 integration, WDDM TDR safety, and full GB-1 validation/benchmarking against
  Embree and the FP64 reference.
- **Action/decision:**
  - Added CMake `--optix-ir` compilation + `cmake/bin_to_header.cmake` header embedding so
    `rftrace._optix` loads self-contained IR blobs with no runtime file-path fragility; avoided
    `--use_fast_math` to preserve IEEE NaN/Inf hit/miss semantics.
  - Added `rftrace._core` (`src/native/core/bindings.cpp`) to register `Capabilities`,
    `BuildStats`, and `QueryStats` once across `_embree` and `_optix` (resolved nanobind's
    duplicate-type registration `RuntimeWarning`).
  - Implemented two dedicated OptiX pipelines: closest-hit (5 payload registers, pre-initialized
    miss sentinels) and any-hit occlusion (1 payload register, `TERMINATE_ON_FIRST_HIT` +
    `DISABLE_CLOSESTHIT`), compacted GAS (`ALLOW_COMPACTION` + `optixAccelCompact`), reusable
    device ray/hit staging buffers, `NOMINMAX` guard for MSVC `<windows.h>`, and `≤ 500k`-ray
    sub-batching to avoid WDDM's ~2 s TDR timeout.
  - Updated `scripts/vsdev.py` to forward machine `CUDA_PATH` when shells predate CUDA install.
- **Alternatives and tradeoffs:** Compiled to `--optix-ir` instead of text `--ptx` (faster
  module load, supported by CUDA 13.1 + OptiX 9.1). Freed temporary vertex/index build buffers
  immediately after `optixAccelBuild` so all four `10M`-triangle scenes fit comfortably inside
  the 6 GiB RTX 4050 VRAM (`≤ 583 MiB` resident, `≤ 1.33 GiB` transient build peak).
- **Evidence/result:**
  - Zero-warning `/W4 /WX` build; `204/204` pytest tests pass (`177` CPU + `27` GPU); ruff clean.
  - V-G-05 and V-G-07 (OptiX watertightness, 0 leaks) pass.
  - `SIM-20261207-004`: 216/216 GB-1 GPU workloads completed, 48/48 A1 accuracy passed
    (`max |Δt|/D = 1.03e-6`), peak kernel throughput `3.65 Grays/s` (`city coherent any`),
    `10×–54×` kernel speedup over 16-core Embree, and `2×–3.2×` smaller compacted BVH.
  - `SIM-20261207-003` (V-G-06): thin slabs 100 % front-face down to `1e-6·D`; secondary-ray
    self-intersection drops from `39.3 %` (OptiX) / `72.4 %` (Embree) at `tmin = 0` to `0.0 %`
    for `tmin ≥ 1e-6·D`.
- **Consequences/risks:** Single-query host-to-device + device-to-host PCIe copies cap end-to-end
  light-scene throughput at `~70–95 Mrays/s`, confirming that M7 propagation should execute
  multi-bounce paths GPU-resident. Sub-2 ms launches show high WDDM `CV` despite tight medians.
- **References:** `SIM-20261207-003`, `SIM-20261207-004`, `docs/validation-plan.md`, ADR-006/007.
- **Next action:** Obtain user approval for M4 (custom CUDA traversal/scheduling) or M6 (RF).

## 2026-12-07 04:30 CST — M4 custom CUDA traversal backend complete

- **Type:** milestone | implementation
- **Context:** Implement a custom CUDA software-traversal backend (ADR-007 M4) with two BVH sources
  and two schedulers, to study divergence/occupancy against OptiX (RT cores) and Embree (CPU).
- **Action/decision:** Added `enable_language(CUDA)` + `_cuda` nanobind module; 32-byte linear BVH
  nodes; Embree SAH BVH export via `rtcBuildBVH` callbacks (node index encoded in the opaque pointer
  to avoid `rtcThreadLocalAlloc` use-after-free); GPU Morton-sorted median-split LBVH (10-bit×3 radix
  sort + complete-tree build + decreasing-order refit); per-ray stack megakernel and a wavefront
  global-work-queue kernel. `scripts/vsdev.py` now sets `CUDA_PATH_V13_1` for the CUDA MSBuild props.
- **Alternatives/tradeoffs:** median-split LBVH (lower BVH quality than SAH) isolates traversal from
  build quality; kernel params passed by value (a device-pointer dereference on the host caused the
  first segfault); the wavefront queue has an unresolved cross-block hit-update race and is marked
  xfail pending a compaction-based rewrite.
- **Evidence/result:** 13 unit tests + 48/48 GB-1 A1 accuracy pass (per-ray); 216/216 baseline
  workloads completed, deterministic. `city` coherent any = 3.62 Grays/s; `boxes` 10M incoherent
  closest = 0.65 Mrays/s (matches Embree's SAH BVH).
- **Consequences/risks:** the wavefront scheduler needs a follow-up. Custom CUDA software traversal
  is ~2-5x slower than OptiX RT cores but ~2-25x faster than 16-thread Embree on heavy scenes.
- **References:** `SIM-20261207-005`, `docs/validation-plan.md`.
- **Next action:** user approval for M5 (Vulkan RT) or M6 (Stage 2 RF).
