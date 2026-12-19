# Benchmarks

Performance workloads only. Correctness is established separately (`docs/validation-plan.md`);
a benchmark result is reported only for a backend that has passed its correctness cases on the
same configuration.

## Common methodology (all benchmarks)

- **Inputs:** deterministic generators with fixed seeds; SHA-256 of scene and ray arrays recorded.
- **Timing:** native-side timers only (`std::chrono::steady_clock` for CPU; CUDA events or
  equivalent GPU timestamps for device work). Report kernel/traversal time **and** end-to-end
  time (including host↔device transfers, setup, and synchronization) separately.
  One-off costs (context creation, module/PTX compilation, pipeline creation) are reported
  separately and never folded into throughput.
- **Repetitions:** ≥3 warm-up runs (discarded), ≥10 measured runs; report median, min, IQR and
  coefficient of variation (CV).
- **Metadata (mandatory):** `scripts/check_env.py --probes --json` record, git commit, full
  config, precision, seeds, checksums, timing method, GPU clocks/power state at start and end.
- **Memory:** acceleration-structure bytes, peak device memory, host peak RSS.
- **Laptop caveats:** the RTX 4050 also drives the Windows desktop (WDDM); record power source
  (AC/battery) and thermal state; close GPU-heavy applications.

## GB-1 — Geometry benchmark 1 (proposed)

**Question:** How do build time, closest-hit/any-hit throughput, memory, and FP32 accuracy scale
with scene size, scene type, and ray coherence for each backend?

### Workload matrix

| Axis | Values |
|---|---|
| Scene type | `boxes` (randomly placed/rotated, 12 tri each); `city` (box buildings on a ground plane — Stage 2 proxy); `spheres` (tessellated icospheres; analytic spheres as an optional backend-capability variant); `soup` (random triangles, high BVH overlap) |
| Triangle count `N` | 1e3, 1e4, 1e5, 1e6, 1e7 (1e7 only where memory allows; must be measured, not assumed) |
| Ray distribution | `coherent` (pinhole grid), `point_source` (Fibonacci-sphere directions from one point — Tx-like), `incoherent` (uniform random origin in AABB, uniform random direction) |
| Ray count `R` | 1e4, 1e5, 1e6, 1e7, batched under a configurable memory budget (default ≤1 GiB GPU for ray + hit buffers) |
| Query | closest hit (`t`, prim id, barycentrics); any hit (occlusion) |
| Precision | FP32 backends; FP64 reference for accuracy only |

### Metrics

- Build: acceleration-structure build time (and GPU upload time separately); structure size.
- Traversal: rays/s (traversal-only and end-to-end).
- Memory: as above.
- Accuracy (vs FP64 brute force, `N ≤ 1e4`, `R ≤ 1e5`): hit/miss agreement, prim-id agreement,
  `|Δt|/D` distribution (max, p99), with rays classified *robust* / *non-robust*.
  A ray is *non-robust* if its reference hit lies within barycentric distance 1e-4 of a triangle
  edge, or the two nearest reference hits differ by `Δt < 1e-4·D`.

### Acceptance criteria (milestone gate, per backend)

- **A1 Correctness:** on robust rays, 100 % hit/miss and prim-id agreement with the FP64
  reference and `|t − t_ref| ≤ 1e-5·D` (rationale in `docs/validation-plan.md` §2); non-robust
  disagreement rate reported.
- **A2 Determinism:** identical config + seed reproduces identical scene/ray checksums;
  repeated runs give identical hit outputs, or the nondeterminism is identified and documented.
- **A3 Stability:** CV of median traversal time reported; CV > 5 % for workloads with
  `R ≥ 1e6` triggers investigation before results are used.
- **A4 Provenance:** every result file contains the complete metadata listed above.
- **A5 Memory safety:** the full sweep completes within 6 GiB VRAM via batching; configurations
  that exceed budgets are skipped and recorded, never crash.
- **A6 Tests:** unit tests for generators and the FP64 reference intersector pass (V-G-01…03).

No throughput targets are set before baselines exist.

## Four-backend comparison snapshot

The published geometry comparison uses the matching intersection of the Embree, OptiX, custom
CUDA, and Vulkan baseline records, not each backend's independently selected peak. The common
set contains 168 workloads: 120 scene-scaling and 48 ray-scaling cases. The scene and ray SHA-256
checksums match across all four datasets for every common workload. Embree's 264-workload baseline
also includes a packet-width study; the GPU baselines each contain 216 workloads.

Traversal-only and end-to-end throughput are reported separately. The GPU traversal figures
exclude the host call, staging copies, synchronization, and readback; the end-to-end figures
include the backend's synchronous query path. CPU Embree uses 16 threads and its scalar-ray
configuration for the matched comparison. Vulkan's full sweep uses `VK_KHR_ray_query`; its
ray-tracing-pipeline mode has correctness coverage but no full performance sweep.

All measurements are from one Windows laptop with an RTX 4050 Laptop GPU. They characterize these
implementations and workloads on that machine, not general performance across NVIDIA, AMD, or Intel
hardware. The raw run metadata marks the OptiX, custom CUDA, and Vulkan baselines as captured from
dirty working trees; this is retained in the public dataset and treated as a provenance limitation.
See `docs/reports/README.md` and `data/benchmarks/README.md` for the report and snapshot details.
