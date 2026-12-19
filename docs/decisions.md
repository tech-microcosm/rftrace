# Architecture Decision Records

Only **approved** decisions are recorded here. Proposals awaiting approval are listed in
`PROJECT.md` §7. ADRs 001–004 record requirements set explicitly in the project brief
(2026-12-06); ADRs 005–008 were approved by the user on 2026-12-06 after the WSL2/Windows
compatibility assessment (`docs/environment.md`, `docs/infrastructure-journal.md`); ADRs 009–012
resolved the remaining initialization questions (`PROJECT.md` §7) on 2026-12-06.

## ADR-001 — WSL2 Ubuntu is the primary development environment

- **Status:** **Superseded by ADR-005** (2026-12-06)
- **Context:** Target machine is Windows 11 Pro + WSL2 Ubuntu with an RTX 4050 Laptop GPU.
- **Decision:** Develop, build, and test primarily in WSL2 Ubuntu.
- **Consequences:** OptiX (unsupported in WSL2) and GPU Vulkan RT (no GPU ICD in WSL2) need a
  separate decision for their execution environment (`docs/environment.md` §3–4).

## ADR-002 — Strict project-local environment isolation

- **Status:** Accepted (project brief; master rules §5.1), 2026-12-06
- **Decision:** Python packages are installed only into the project `.venv/`; WSL and Windows
  environments are separate; system dependencies (drivers, CUDA, Vulkan SDK, compilers) are
  documented, never silently installed or modified. Canonical specs: `pyproject.toml` +
  a platform lock file (`requirements/lock-windows-py312.txt` since ADR-005).
- **Consequences:** Third-party native SDKs are fetched into git-ignored project-local
  directories or installed by the user following documented steps.

## ADR-003 — Python for orchestration, compiled code for performance-critical paths

- **Status:** Accepted (project brief), 2026-12-06
- **Decision:** Python handles configuration, orchestration, experiment management, analysis,
  and FP64 reference implementations. C++/CUDA (and GLSL for Vulkan) implement acceleration
  backends and GPU kernels. The exact binding mechanism is an open decision.

## ADR-004 — Geometry acceleration is separated from propagation physics

- **Status:** Accepted (project brief; master rules §8), 2026-12-06
- **Decision:** Backends only build acceleration structures and answer intersection queries.
  Reflection, transmission, diffraction, antennas, phase, and channel computation live in
  backend-independent modules. Geometry benchmarks and end-to-end propagation benchmarks are
  separate. Backend-specific capabilities are exposed via capability descriptors rather than
  hidden behind a lowest-common-denominator interface.
- **Consequences:** GPU-resident propagation (e.g. physics inside OptiX programs) must reuse the
  same physics formulations and be validated against the CPU reference.

## ADR-005 — Native Windows 11 is the sole development environment

- **Status:** Accepted (user), 2026-12-06. Supersedes ADR-001.
- **Context:** In WSL2, OptiX is not officially supported (driver shim lacks
  `optixQueryFunctionTable`) and Vulkan has no GPU device (llvmpipe only). On native Windows the
  NVIDIA driver 591.86 supports OptiX (9.1 requires R590+) and exposes Vulkan KHR ray tracing.
- **Decision:** Develop, build, test, and benchmark natively on Windows 11. Linux/WSL support is
  deferred; code should avoid gratuitous platform coupling (CMake, standard C++, platform
  specifics isolated in loaders/scripts).
- **Consequences:** All four backends run on the GPU in one OS/driver/compiler environment.
  New Windows-specific concerns: CUDA/MSVC compatibility, WDDM TDR watchdog, WDDM timing
  noise, MAX_PATH, line endings, PowerShell execution policy. The WSL repository at
  `~/projects/rftrace` is retired (history preserved in the Windows clone).

## ADR-006 — Windows native toolchain

- **Status:** Accepted (user), 2026-12-06
- **Decision:** MSVC (Visual Studio 2022 17.x, toolset 14.44) as host compiler; CMake + Ninja
  (bundled with VS Build Tools, or newer) driven by `CMakePresets.json` inside a VS developer
  environment; CUDA Toolkit **13.1 Update 1** for Windows (newest toolkit not exceeding the
  driver's CUDA 13.1 capability; VS 2022 17.x is listed as supported). Target `sm_89`.
  The CUDA installer's display-driver component must not be installed.
- **Consequences:** Toolkit versions newer than the driver must not be used (OptiX compiles
  through the driver). Driver upgrades require re-checking this ADR.

## ADR-007 — Backend order

- **Status:** Accepted (user), 2026-12-06
- **Decision:** Embree CPU reference (M2) → OptiX as first GPU backend (M3) → custom CUDA
  traversal/scheduling studies (M4) → Vulkan RT (M5).

## ADR-008 — Third-party native SDK acquisition

- **Status:** Accepted (user), 2026-12-06
- **Decision:** Embree **4.4.1** (`embree-4.4.1.x64.windows.zip`, official RenderKit release)
  and OptiX headers **v9.1.0** (`github.com/NVIDIA/optix-dev`) are fetched by a project script
  into git-ignored `third_party/downloads/`, verified by pinned SHA-256. System toolkits that
  need administrator rights (CUDA Toolkit, later Vulkan SDK) are installed by the user
  following documented steps, after the agent confirms version compatibility.

## ADR-009 — Python ↔ native boundary: nanobind + scikit-build-core

- **Status:** Accepted (user), 2026-12-06
- **Context:** M2+ backends are C++/CUDA; benchmarks must time native work without Python
  overhead, and scene/ray arrays (NumPy) should cross the boundary without copies.
- **Decision:** Native backends are exposed as Python extension modules built with
  **nanobind**, packaged with **scikit-build-core** (CMake), in a `[build-system]` added to
  `pyproject.toml` when the first native module lands (M2). Arrays cross as `nb::ndarray`
  (zero-copy, C-contiguous, dtype/shape checked); native code performs its own timing.
- **Alternatives:** pybind11 (heavier, slower compile, also zero-copy); standalone executables
  with file I/O (no binding, but serialization overhead and duplicated orchestration).
- **Consequences:** Exact nanobind / scikit-build-core versions are pinned (≥7 days old) at M2.
  Until then pytest uses `pythonpath = ["src"]`. CUDA/OptiX code is compiled by the same CMake
  project (nvcc + MSVC 14.44).

## ADR-010 — Units, coordinate, and phase conventions

- **Status:** Accepted (user), 2026-12-06
- **Decision:** The conventions in [`docs/models/conventions.md`](models/conventions.md) are
  normative: SI units; right-handed Cartesian, z up; FP64 scene storage relative to a local
  origin; 3GPP TR 38.901 zenith θ / azimuth φ; `exp(+jωt)` with outgoing waves `exp(−jkr)/r`;
  complex square roots on the branch `Im ≤ 0`; outward surface normals with counter-clockwise
  winding seen from outside.
- **Consequences:** M1 scene generators produce outward CCW closed meshes in z-up frames.
  Changing any convention requires a superseding ADR.

## ADR-011 — Stage 2 reference path search: exact image method before SBR

- **Status:** Accepted (user), 2026-12-06
- **Decision:** The Stage 2 (M6) reference is an exact image-method path search (LOS +
  specular reflections up to a configurable order, with visibility validation). SBR is added
  later (M7) as a scalable candidate search and validated against the image method.

## ADR-012 — Configuration format: TOML via `tomllib`

- **Status:** Accepted (user), 2026-12-06
- **Decision:** Experiment and benchmark configurations are TOML files under `configs/`, read
  with the standard-library `tomllib` (read-only; no new dependency). Units are explicit in key
  names or comments; seeds and precision are mandatory fields.
