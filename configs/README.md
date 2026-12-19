# Configurations

Version-controlled experiment and benchmark configurations. A run is reproducible from its
config file, the git commit, and the recorded environment.

Format (ADR-012): TOML files read with the standard-library `tomllib`, one file per experiment.
Every config states units explicitly in key names or comments, seeds, precision, and memory
budgets.

## Available configurations

- [`benchmarks/gb1_embree_smoke.toml`](benchmarks/gb1_embree_smoke.toml): fast Embree GB-1 smoke
  check (`N = 1e3`, `R = 1e4`, all 4 scenes × 3 ray types + FP64 accuracy).
- [`benchmarks/gb1_embree_baseline.toml`](benchmarks/gb1_embree_baseline.toml): full M2 Embree
  CPU baseline (all GB-1 axes up to `N = 1e7`, `R = 1e7`, accuracy checks, and AVX2 8-wide
  packet study; SIM-20261207-002).
- [`benchmarks/gb1_optix_smoke.toml`](benchmarks/gb1_optix_smoke.toml): fast OptiX 9.1 GPU
  smoke check (`N = 1e3`, `R = 1e4`, all 4 scenes × 3 ray types + FP64 accuracy).
- [`benchmarks/gb1_optix_baseline.toml`](benchmarks/gb1_optix_baseline.toml): full M3 OptiX
  9.1 GPU baseline (all GB-1 axes up to `N = 1e7`, `R = 1e7`, TDR-safe `≤ 500k` ray batches,
  VRAM guards; SIM-20261207-004).
- [`benchmarks/gb1_cuda_smoke.toml`](benchmarks/gb1_cuda_smoke.toml) / [`gb1_cuda_baseline.toml`](benchmarks/gb1_cuda_baseline.toml):
  M4 custom CUDA traversal (per-ray scheduler, Embree BVH export or GPU LBVH; SIM-20261207-005).
- [`benchmarks/gb1_vulkan_smoke.toml`](benchmarks/gb1_vulkan_smoke.toml) / [`gb1_vulkan_baseline.toml`](benchmarks/gb1_vulkan_baseline.toml):
  M5 Vulkan ray tracing (`VK_KHR_ray_query` mode; `ray_tracing_pipeline` available via
  `backend.options.mode`; SIM-20261217-006).
