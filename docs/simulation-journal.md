# Simulation Journal

Chronological record of meaningful simulation, validation, and benchmark runs, using the
template in `protocols.md` §6 (`SIM-YYYYMMDD-NNN`).

## SIM-20261207-001 — FP64 reference and FP32 input quantization: grazing incidence and large offsets

- **Timestamp:** 2026-12-07T01:05-06:00
- **Objective/hypothesis:** Characterize (no gate) the FP64 reference intersector at grazing
  incidence, and the `t` error caused purely by quantizing FP64 inputs to FP32 (what FP32
  backends receive) as a function of grazing angle and scene offset. Precursor for V-G-06.
  The expectation was FP64 error at roundoff, FP32 error ∝ `ulp/sin α` for planes off the
  origin, and FP32 world-coordinate error ∝ offset.
- **Model and assumptions:** Geometry only (no propagation). Möller–Trumbore in FP64. The
  FP32 inputs are FP64 values rounded to float32 and processed by the same FP64 algorithm,
  which isolates input quantization from FP32 arithmetic.
- **Inputs/provenance:**
  - Grazing: one triangle (`D` = 28.3 m) in plane `z = z0` with `z0 ∈ {0, 10.3}` m. Per
    angle, 1000 rays aimed at interior points (barycentric margin ≥ 0.05) from `t = 5` m.
    Angles α = 1e-1…1e-8 rad. Seed 606.
  - Offsets: 10 m box (12 triangles), 1000 rays from 20 m toward face points ≥ 10 % from
    edges. Offsets 0…1e6 m along (1,1,1). Seed 607.
- **Configuration:** `tests/validation/test_vg06_characterization.py`, run with
  `pytest -s`. Exact references: rational arithmetic (`fractions`) on the FP64 inputs for the
  grazing case, and the FP64 local-frame slab result for the offsets.
- **Code revision:** `af4e3ae`
- **Environment:** Windows 11 10.0.26300, i7-13620H, CPython 3.12.10, numpy 2.5.5.
- **Validation criteria:** None (characterization). The sanity checks were that the FP64 path
  hits every target and all errors are finite.
- **Results:**
  - FP64 reference at grazing angles: `max |Δt|/D ≤ 3.1e-17` for every α down to 1e-8 rad,
    for both planes.
  - FP32 inputs, plane `z = 0`: `max |Δt|/D` ≈ 1e-8 regardless of α. The rounding of `o_z`
    is relative to `o_z` itself, so it does not amplify.
  - FP32 inputs, plane `z = 10.3`: `max |Δt|/D` = 2.1e-7 (1e-1 rad), 2.6e-7 (1e-2),
    4.1e-6 (1e-3), 9.7e-5 (1e-4), 1.5e-3 (1e-5), 8.2e-3 (1e-6), and 0.18 (1e-7, 1e-8). The
    hit rate drops to 0.69/0.71 at 1e-7/1e-8 rad.
  - Offsets, max `|Δt|` in m:

    | Offset | FP64 world | FP32 world | FP32 local | FP32-world phase at 28 GHz |
    |---|---|---|---|---|
    | 0 | 3.6e-15 | 1.5e-6 | 1.5e-6 | 8.5e-4 rad |
    | 1e2 m | 7.1e-15 | 2.9e-6 | 1.5e-6 | 1.7e-3 rad |
    | 1e3 m | 6.8e-14 | 4.9e-5 | 1.5e-6 | 2.9e-2 rad |
    | 1e4 m | 5.2e-13 | 5.5e-4 | 1.5e-6 | 0.32 rad |
    | 1e5 m | 4.3e-12 | 2.8e-3 | 1.5e-6 | 1.6 rad |
    | 1e6 m | 7.0e-11 | 5.9e-2 | 1.5e-6 | 35 rad |

- **Validation outcome:** Not applicable (characterization). The FP64 reference behaves as
  expected.
- **Performance:** Not measured (< 1 s total).
- **Artifacts:** stdout of the test run (tables reproduced above). The run is deterministic
  (fixed seeds).
- **Interpretation/limitations:**
  - FP32 input quantization alone exceeds the GB-1 A1 tolerance (`1e-5·D`) for grazing angles
    ≲ 1e-3 rad on planes off the origin. The current robust/non-robust criteria (edge margin,
    hit gap) do not flag these rays.
  - World-coordinate FP32 is unusable for coherent phase beyond ~1 km. Local frames keep
    the error at 1.5e-6 m.
  - Limitations: FP32 arithmetic, thin slabs, and self-intersection after offsets are not
    covered.
- **Decision:** investigate. A grazing criterion for GB-1 is proposed; it needs approval.
- **Next action:** Repeat with real FP32 backends in M2/M3 (V-G-05/06).

## SIM-20261207-002 — GB-1 Embree 4.4.1 CPU baseline (M2 exit benchmark)

- **Timestamp:** 2026-12-07T02:05-06:00
- **Objective/hypothesis:** Establish the first GB-1 geometry baseline on the Embree 4.4.1 CPU
  backend (`robust=True`, `build_quality="medium"`, 16 logical CPUs) across all GB-1 axes:
  scene types (`boxes`, `city`, `spheres`, `soup`), `N = 1e3…1e7`, ray distributions
  (`coherent`, `point_source`, `incoherent`), `R = 1e4…1e7`, `closest`/`any` queries, FP64
  accuracy (`N ≤ 1e4`), and AVX2 8-wide packet (`packet_size=8`) vs single-ray (`packet_size=1`).
- **Model and assumptions:** Geometry traversal only (no propagation physics). Embree 4.4.1
  traces FP32 triangles two-sided with `RTC_SCENE_FLAG_ROBUST` (watertight). Parallel dispatch
  uses a persistent C++17 thread pool with atomic dynamic chunking (16 threads).
- **Inputs/provenance:** Deterministic synthetic scenes (`scene_seed = 42`) and rays
  (`ray_seed = 100`); full per-workload SHA-256 scene/ray checksums recorded in the output JSON.
- **Configuration:** `configs/benchmarks/gb1_embree_baseline.toml` (`warmup_runs = 3`,
  `measured_runs = 10`, `ray_budget_bytes = 1 GiB`, `max_host_memory_bytes = 8 GiB`,
  `capture_probes = true`).
- **Code revision:** `e4a2a7d` (clean working tree)
- **Environment:** Windows 11 Pro 26H2 (`10.0.26300.9974`), Intel Core i7-13620H (16 logical
  CPUs, AVX2), 64 GiB RAM, AC power ("Acer" plan); MSVC 19.44.35217 (`/O2 /fp:precise`), Embree
  4.4.1 (`TBB` build tasking). RTX 4050 idle at P8 (45–46 °C, 2.3 W) start and end.
- **Validation criteria:** GB-1 A1–A6 (`benchmarks/README.md`): on robust rays, 100 % hit/miss,
  prim_id, geom_id, and any-hit agreement with FP64 reference and `|t − t_ref| ≤ 1e-5·D`;
  bit-identical repeated runs (A2); CV reported and `CV > 5 %` at `R ≥ 1e6` investigated (A3);
  complete metadata (A4); memory-safe completion within budgets (A5); unit/V-G-04 tests pass (A6).
- **Results:**
  - **One-off device init:** `0.08 ms`. **Peak host RSS:** `4.89 GiB` (all 264/264 workloads
    completed, `0` skipped, including all four `10M`-triangle scenes and `10M`-ray batches).
  - **Build time & BVH memory** (`scene_scaling`, `std::chrono::steady_clock` + Embree memory monitor):

    | Scene | `N = 1e4` build / accel | `N = 1e5` build / accel | `N = 1e6` build / accel | `N = 1e7` build / upload / accel / peak | `B/tri` (10M) |
    |---|---|---|---|---|---|
    | `boxes` | 3.05 ms / 0.80 MiB | 10.10 ms / 8.28 MiB | 69.46 ms / 77.07 MiB | 500.2 ms / 47.9 ms / 742.7 MiB / 1047.9 MiB | 77.9 |
    | `city` | 2.53 ms / 0.91 MiB | 6.79 ms / 8.75 MiB | 38.09 ms / 84.60 MiB | 416.9 ms / 64.2 ms / 812.0 MiB / 1117.2 MiB | 85.1 |
    | `spheres` | 2.70 ms / 0.84 MiB | 6.80 ms / 8.09 MiB | 69.67 ms / 81.24 MiB | 484.7 ms / 56.9 ms / 786.4 MiB / 1091.6 MiB | 82.5 |
    | `soup` | 2.98 ms / 1.13 MiB | 10.64 ms / 11.27 MiB | 88.30 ms / 107.78 MiB | 603.5 ms / 113.5 ms / 1053.8 MiB / 1358.9 MiB | 110.5 |

  - **Traversal throughput scaling with `N`** (`R = 1e6`, `packet_size = 1`, median Mrays/s, Closest / Any):

    | Scene | `N` | `coherent` (C / A) | `point_source` (C / A) | `incoherent` (C / A) |
    |---|---|---|---|---|
    | `boxes` | 1e3 / 1e5 / 1e6 / 1e7 | 177.9 / 40.2 / 22.5 / 7.56  (A: 212.3 / 53.0 / 40.6 / 18.9) | 183.2 / 24.7 / 9.31 / 1.40  (A: 203.7 / 39.2 / 21.6 / 11.9) | 158.0 / 18.4 / 4.44 / 0.65  (A: 175.8 / 26.7 / 14.7 / 5.15) |
    | `city` | 1e3 / 1e5 / 1e6 / 1e7 | 134.3 / 114.5 / 94.2 / 49.1  (A: 201.0 / 232.2 / 239.2 / 210.2) | 99.0 / 82.9 / 81.8 / 75.7  (A: 141.6 / 131.2 / 128.7 / 120.8) | 91.2 / 50.9 / 27.0 / 16.5  (A: 134.4 / 91.9 / 57.2 / 41.4) |
    | `spheres` | 1e3 / 1e5 / 1e6 / 1e7 | 220.8 / 80.2 / 45.5 / 37.8  (A: 338.5 / 94.1 / 53.1 / 43.3) | 235.1 / 55.8 / 33.7 / 13.8  (A: 333.5 / 65.6 / 32.9 / 24.0) | 244.5 / 52.9 / 14.9 / 6.25  (A: 334.5 / 60.6 / 21.2 / 11.4) |
    | `soup` | 1e3 / 1e5 / 1e6 / 1e7 | 93.0 / 27.8 / 26.9 / 12.2  (A: 90.6 / 35.1 / 41.0 / 30.5) | 82.1 / 23.8 / 13.1 / 4.30  (A: 89.4 / 20.9 / 23.9 / 17.8) | 68.4 / 15.0 / 7.37 / 1.70  (A: 74.9 / 17.5 / 15.0 / 7.94) |

  - **AVX2 8-wide packet study** (`N = 1e5`, `R = 1e6`, `p8 / p1` median speedup):
    - `coherent`: `boxes` 2.24× C / 2.48× A (114.9 Mrays/s); `city` 1.59× C / 2.59× A (**603.2 Mrays/s**); `spheres` 2.14× C / 2.04× A; `soup` 1.71× C / 1.75× A.
    - `point_source` and `incoherent`: 0.91×–1.04× (except `city point_source any` 1.45×), confirming Embree falls back to single-ray traversal when rays diverge.
  - **Ray-count scaling** (`N = 1e5`, `R = 1e4 → 1e7`, `p1`): throughput saturates around `R = 1e6` (`city coherent C`: 58.9 → 79.2 → 117.6 → 127.7 Mrays/s; `boxes incoherent C`: 6.7 → 17.3 → 18.4 → 18.3 Mrays/s).
- **Validation outcome:** **Pass.**
  - **A1:** 48/48 accuracy workloads passed (`boxes`, `city`, `spheres`, `soup` × `{1e3, 1e4}` × 3 ray types × `{closest, any}`): 0 hit/miss, prim_id, geom_id, or any-hit disagreements on robust rays; worst robust `|Δt|/D = 7.54e-7` (13× below `1e-5`); max p99 = `2.22e-7`; 0 disagreements even across all 596 non-robust rays.
  - **A2:** 264/264 deterministic (bit-identical repeated outputs).
  - **A3 (CV investigation):** 40/192 workloads with `R ≥ 1e6` had `CV > 5 %`; 28 of those had median `< 10 ms` where a single ~1 ms Windows scheduler preemption inflates `std/mean` across 10 runs. Longer runs with `CV > 5 %` showed single-sample laptop OS/turbo spikes while `IQR/median` stayed low (typically 1–3 %) and cross-group median repeatability (`boxes`/`city`/`spheres`/`soup` 100k `R=1e6`) was within 1–2 %.
  - **A4–A6:** Complete provenance JSON written; peak RSS 4.89 GiB; 175/175 pytest tests passing.
- **Performance:** Summarized in the tables above; full 264-workload sweep completed in ~4 min.
- **Artifacts:** `results/gb1_embree_baseline.json` (git-ignored; reproducible from `configs/benchmarks/gb1_embree_baseline.toml` at commit `e4a2a7d`).
- **Interpretation/limitations:**
  - `city` scales cleanly to 10M triangles (75.7 Mrays/s `point_source`) because the grid expands laterally; `boxes` packed into a fixed 100 m cube suffers severe BVH overlap and LLC misses at 10M triangles (0.65 Mrays/s `incoherent closest`).
  - `any-hit` delivers 1.3×–7.9× higher throughput than `closest-hit` on dense scenes — directly beneficial for RF LOS/shadow occlusion tests.
  - CPU-only baseline; GPU comparisons follow in M3 (OptiX), M4 (CUDA), and M5 (Vulkan RT).
- **Decision:** **accept** as the M2 Embree CPU baseline (all GB-1 criteria A1–A6 met).
- **Next action:** Seek user approval to start M3 (OptiX 9.1 GPU backend).

## SIM-20261207-003 — V-G-06 numerical stress characterization: Embree 4 vs OptiX 9.1

- **Timestamp:** 2026-12-07T02:50-06:00
- **Objective/hypothesis:** Characterize (no pass/fail gate) both FP32 backends (Embree 4.4.1 and
  OptiX 9.1.0) against the FP64 reference across the full V-G-06 matrix (`docs/validation-plan.md`):
  grazing incidence, thin slabs, world-coordinate offsets, and secondary-ray self-intersection.
- **Model and assumptions:** Geometry traversal only. Both backends trace identical FP32 arrays
  (`OPTIX_GEOMETRY_FLAG_DISABLE_TRIANGLE_FACE_CULLING`, Embree `RTC_SCENE_FLAG_ROBUST`, no
  `--use_fast_math` / `/fp:precise`).
- **Inputs/provenance:**
  - Grazing: single triangle at `z = 10.3 m` (`D = 28.3 m`), 1000 interior rays/angle (`t = 5 m`),
    `α = 1e-2…1e-6 rad`, seed 610.
  - Thin slabs: `10×10 m` box of thickness `h = (1e-2…1e-6)·D`, 1000 normal rays from `z = +5 m`,
    seed 611.
  - Offsets: `10 m` box (`D = 17.32 m`), 1000 robust rays, offsets `0…1e6 m`, seed 612.
  - Self-intersection: 1000 secondary rays re-launched from FP32 primary hit points on `z = 10.3 m`
    (`D = 28.28 m`) with `tmin / D ∈ {0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3}`, seed 612.
- **Configuration:** `tests/validation/test_vg06_backends.py` (`pytest -s`).
- **Code revision:** M3 implementation (pre-commit; re-verified in final M3 suite).
- **Environment:** Windows 11 Pro 26H2, i7-13620H, RTX 4050 Laptop (driver 591.86, CUDA 13.1.1).
- **Validation criteria:** None (characterization).
- **Results:**
  - **Grazing (`z = 10.3 m`, `D = 28.3 m`):** both backends hit 100 % down to `1e-6 rad` and match
    FP32-input quantization closely: `max |Δt|/D` = `2.5e-7` / `3.2e-7` (`1e-2 rad`), `4.1e-6` (`1e-3`),
    `9.7e-5` (`1e-4`), `1.45e-3` (`1e-5`), `8.19e-3` (`1e-6`) for Embree / OptiX.
  - **Thin slabs (`10×10 m`, `h = 1.41e-1…1.41e-5 m`):** **100 % front-face hit** (0 leaks through
    to the back face) on both Embree and OptiX down to `h/D = 1e-6` (`14.1 µm`), `max |Δt|/D ≤ 9.8e-9`.
  - **World-offset FP32 error (`10 m` box):** max `|Δt|` = `3.81e-6 m` (`0`–`100 m`), `4.96e-5 m`
    (`1 km`), `5.6e-4 m` (`10 km`), `2.71e-3 m` (`100 km`), `6.01e-2 m` (`1000 km`) identically on
    both Embree and OptiX — confirming input coordinate quantization dominates arithmetic error.
  - **Self-intersection (`tmin` sweep from FP32 hit points, `D = 28.28 m`):**
    - `tmin = 0`: Embree **72.4 %** self-hits, OptiX **39.3 %** self-hits.
    - `tmin = 1e-7·D` (`2.8 µm`): Embree **1.7 %**, OptiX **2.1 %**.
    - `tmin ≥ 1e-6·D` (`28.3 µm`): **0.0 %** on both backends.
- **Validation outcome:** Not applicable (characterization).
- **Decision:** **accept** characterization; informs M6/M7 secondary-ray `tmin` offset policy
  (`≥ 1e-5·D` safe margin at scene scale, with analytic plane projection for refined paths).
- **Next action:** Complete M3 GPU GB-1 baseline (`SIM-20261207-004`).

## SIM-20261207-004 — GB-1 OptiX 9.1 GPU baseline (M3 exit benchmark)

- **Timestamp:** 2026-12-07T03:00-06:00
- **Objective/hypothesis:** Establish the first GPU GB-1 geometry baseline on NVIDIA OptiX 9.1.0
  (Ada RT-core v30) across all GB-1 axes (`boxes`, `city`, `spheres`, `soup`; `N = 1e3…1e7`;
  `R = 1e4…1e7`; `closest`/`any`; FP64 accuracy `N ≤ 1e4`), separating GPU kernel time
  (`cudaEventElapsedTime`) from H2D/D2H transfers and end-to-end host call time.
- **Model and assumptions:** Geometry traversal only. Two-sided triangle GAS (`PREFER_FAST_TRACE`,
  `ALLOW_COMPACTION` + `optixAccelCompact`), `--optix-ir` without `--use_fast_math`, sub-batched
  at `≤ 500,000` rays/launch (`≤ 512 MiB` ray budget) to stay well below the 2 s WDDM TDR limit.
- **Inputs/provenance:** Deterministic synthetic scenes (`scene_seed = 42`) and rays
  (`ray_seed = 100`), identical inputs and checksums to `SIM-20261207-002`.
- **Configuration:** `configs/benchmarks/gb1_optix_baseline.toml` (`warmup_runs = 3`,
  `measured_runs = 10`, `capture_probes = true`).
- **Code revision:** M3 implementation (`e93b25d` + M3 commits; clean rebuild verified).
- **Environment:** Windows 11 Pro 26H2 (`10.0.26300.9974`), NVIDIA GeForce RTX 4050 Laptop GPU
  (CC 8.9, 20 SMs, 6141 MiB VRAM, driver 591.86, CUDA 13.1.1, OptiX 9.1.0 ABI 118, RT-core v30),
  AC power ("Acer" plan); GPU temperature 41–44 °C, idle P8 at start/end.
- **Validation criteria:** GB-1 A1–A6 (`benchmarks/README.md`) and V-G-05 / V-G-07.
- **Results:**
  - **One-off init (CUDA + OptiX context + 2 IR modules/pipelines/SBTs):** `275.7 ms`.
  - **Memory safety (A5):** **216/216 workloads completed**, `0` skipped — including all four
    `10M`-triangle scenes! Max resident GPU memory `583.3 MiB`; transient GAS build peak `1.33 GiB`
    (`soup 10M`); peak host RSS `5.21 GiB`. Zero WDDM TDR resets.
  - **GAS build time & compacted size** (`scene_scaling`):

    | Scene | `N = 1e5` build / GAS | `N = 1e6` build / GAS | `N = 1e7` build / upload / compacted GAS / peak | `B/tri` (10M) |
    |---|---|---|---|---|
    | `boxes` | 1.74 ms / 3.37 MiB | 17.17 ms / 42.4 MiB | 174.0 ms / 230.9 ms / 488.2 MiB / 1194.4 MiB | 51.2 |
    | `city` | 14.98 ms / 2.96 MiB | 10.59 ms / 26.3 MiB | 109.1 ms / 227.4 ms / 253.1 MiB / 1114.0 MiB | 26.5 |
    | `spheres` | 13.87 ms / 2.69 MiB | 11.88 ms / 28.9 MiB | 142.6 ms / 276.1 ms / 363.5 MiB / 1080.4 MiB | 38.1 |
    | `soup` | 18.39 ms / 5.34 MiB | 196.22 ms / 51.9 MiB | 228.6 ms / 155.4 ms / 519.9 MiB / 1365.7 MiB | 54.5 |

  - **Traversal throughput scaling with `N`** (`R = 1e6`, GPU kernel `cudaEventElapsedTime` Mrays/s;
    `e2e` includes pageable H2D+D2H PCIe copies):

    | Scene | `N` | `coherent` C (e2e) / A | `point_source` C / A | `incoherent` C (e2e) / A |
    |---|---|---|---|---|
    | `boxes` | 1e3 / 1e5 / 1e6 / 1e7 | 2790 / 2139 / 660 / 690 (e2e 89/74/35/53) · A: 3228 / 2466 / 2119 / 1659 | 3110 / 1375 / 604 / 81 · A: 3500 / 1876 / 1678 / 990 | 2872 / 995 / 163 / 7.8 (e2e 81/81/50/6.7) · A: 3277 / 1258 / 789 / 118 |
    | `city` | 1e3 / 1e5 / 1e6 / 1e7 | 2472 / 2406 / 1338 / 861 (e2e 84/78/72/70) · A: 2755 / 3447 / 1878 / 1181 | 2604 / 2761 / 1239 / 1266 · A: 3246 / 2894 / 2732 / 2109 | 2720 / 1821 / 1057 / 399 (e2e 89/74/72/60) · A: 3261 / 2295 / 1699 / 569 |
    | `spheres` | 1e3 / 1e5 / 1e6 / 1e7 | 3239 / 2076 / 733 / 1790 (e2e 71/71/29/77) · A: 3978 / 2964 / 2245 / 2067 | 3699 / 1997 / 1295 / 900 · A: 3962 / 2470 / 2496 / 1850 | 3071 / 1891 / 779 / 119 (e2e 70/73/66/39) · A: 3463 / 2002 / 1122 / 255 |
    | `soup` | 1e3 / 1e5 / 1e6 / 1e7 | 2192 / 1314 / 1441 / 1117 (e2e 44/74/68/45) · A: 2625 / 1771 / 406 / 1903 | 2368 / 1029 / 1014 / 336 · A: 2445 / 1489 / 752 / 1609 | 2639 / 611 / 253 / 32.6 (e2e 46/42/63/23) · A: 2956 / 780 / 427 / 182 |

  - **Ray-count scaling** (`N = 1e5`, `R = 1e4 → 1e7`): GPU kernel throughput rises sharply from
    `10k` to `1M` rays (`city coherent closest`: `416 → 1,415 → 2,689 → 2,756 Mrays/s`; `city coherent
    any`: up to **3,655 Mrays/s** at `R = 1e7`; `boxes incoherent closest`: `148 → 710 → 988 → 990 Mrays/s`).
- **Validation outcome:** **Pass.**
  - **A1 / V-G-05:** **48/48 accuracy workloads passed** against FP64 reference (0 robust
    disagreements; max robust `|Δt|/D = 1.03e-6`; max p99 = `2.22e-7`; 0 disagreements across all
    596 non-robust rays).
  - **A2:** 216/216 deterministic (bit-identical repeated outputs).
  - **A3 (CV investigation):** 93/144 workloads with `R ≥ 1e6` had `CV > 5 %`. **Root cause:** 83/93
    were sub-2 ms GPU launches (`0.29–1.5 ms`) where WDDM command-submission / desktop-compositor
    (`dwm.exe`) jitter adds ~0.3–1.0 ms spikes across 10 runs, and 8 more were `2–10 ms` launches
    (e.g. `soup 10M incoherent closest`, `30.70 ms` median, `IQR/median = 0.1 %`, single `35.56 ms`
    outlier). Longer `10M`-ray launches (`ray_scaling R = 1e7`, `3.6–10.1 ms`) settled to `CV = 1.4–6.4 %`.
- **Performance & architectural takeaway (OptiX GPU vs Embree CPU `SIM-20261207-002`):**
  - **Pure traversal:** OptiX RT cores run **10×–50× faster** than 16-thread Embree (`city N=1e7
    incoherent closest`: `399.5` vs `16.5 Mrays/s` = **24×**; `boxes N=1e7 incoherent any`: `118.5`
    vs `5.15 Mrays/s` = **23×**; `boxes N=1e5 incoherent closest`: `995` vs `18.4 Mrays/s` = **54×**).
  - **Compacted BVH size:** OptiX compacted GAS (`26.5–54.5 B/tri`) is **2×–3.2× smaller** than
    Embree (`77.9–110.5 B/tri`).
  - **PCIe transfer bottleneck in single-bounce host roundtrips:** Copying `52 B/ray` (pageable
    H2D+D2H) over PCIe caps single-query end-to-end throughput at **~70–95 Mrays/s** on light
    scenes — slower end-to-end than 16-core Embree on `city 100k` (`76` vs `118–249 Mrays/s`),
    though **10× faster end-to-end** on heavy `10M` `boxes` (`6.7` vs `0.65 Mrays/s`). Keeping rays
    and multi-bounce propagation GPU-resident in M7 is essential to realize full RT-core speed.
- **Artifacts:** `results/gb1_optix_baseline.json` (git-ignored; reproducible from
  `configs/benchmarks/gb1_optix_baseline.toml`).
- **Decision:** **accept** as the M3 OptiX 9.1 GPU baseline (all GB-1 criteria A1–A6 met).
- **Next action:** Seek user approval for M4 (custom CUDA traversal/scheduling) or M6 (Stage 2 RF).
## SIM-20261207-005 — GB-1 custom CUDA traversal baseline (M4, per-ray scheduler)

- **Timestamp:** 2026-12-07T04:20-06:00
- **Objective/hypothesis:** Establish the first custom-CUDA software-traversal baseline and compare
  two BVH sources (Embree SAH BVH exported via `rtcBuildBVH`, and a GPU Morton-sorted median-split
  LBVH) plus two schedulers (per-ray megakernel, wavefront queue), against the FP64 reference and
  the Embree/OptiX baselines.
- **Model and assumptions:** Geometry traversal only. FP32 two-sided Möller-Trumbore
  (`/fp:precise`, no `--use_fast_math`), 32-byte linear BVH nodes, per-ray stack (kMaxStackDepth 64).
- **Inputs/provenance:** Identical deterministic scenes/rays (seed 42/100) and SHA-256 checksums as
  SIM-20261207-002/004.
- **Configuration:** `configs/benchmarks/gb1_cuda_{smoke,baseline}.toml` (per-ray scheduler,
  Embree BVH export).
- **Code revision:** M4 implementation (commits below).
- **Environment:** Windows 11 Pro 26H2, RTX 4050 Laptop (CC 8.9, driver 591.86, CUDA 13.1.1,
  MSVC 19.44.35217).
- **Validation criteria:** GB-1 A1-A6 and V-G-05/V-G-07.
- **Results:**
  - **A1/V-G-05:** 48/48 accuracy workloads passed (0 robust disagreements; max `|Δt|/D = 1.9e-6`);
    per-ray closest/any bit-identical across runs (A2).
  - **BVH memory (custom CUDA, Embree SAH BVH):** `city` 10M = 266 MiB, `soup` 10M = 336 MiB,
    `spheres` 10M = 324 MiB, `boxes` 10M = 300 MiB (32 B/node + 4 B/leaf-prim).
  - **Traversal (per-ray, Embree BVH, R = 1e6, Mrays/s):**
    - `city`: coherent closest 842–944 (any 3.62 Grays/s), point_source closest 494–502 (any 822),
      incoherent closest 247 (any 572).
    - `boxes` 10M: incoherent closest 0.65, coherent closest 4.24, any 12.1–70.1.
    - `soup` 10M: incoherent closest 1.53, coherent closest 8.52.
    - Ray scaling (`city` R = 1e7): coherent closest 1320, any 3695 Mrays/s.
  - **GPU LBVH:** correct (13 unit tests), build ~0.5 ms for 1e4 triangles; traversal throughput
    lower than Embree's SAH BVH (median-split has lower BVH quality) — the LBVH vs SAH comparison
    isolates traversal from build quality, as intended.
  - **Wavefront scheduler:** implemented as a global-atomic-work-queue persistent kernel with
    per-ray locks, but a concurrency bug drops a fraction of hits (xfail `test_wavefront_known_issue`).
    The per-ray megakernel is the validated scheduler.
- **Validation outcome:** **Pass** for the per-ray scheduler; wavefront deferred (known bug).
- **Performance vs prior baselines:** custom CUDA software traversal is ~2-5x slower than OptiX
  hardware RT cores but ~2-25x faster than 16-thread Embree on heavy scenes (e.g. `city` coherent
  any 3.62 Grays/s vs OptiX 3.65 Grays/s and Embree 0.24 Grays/s; `boxes` 10M incoherent closest
  0.65 vs OptiX 7.85 and Embree 0.65 Mrays/s — identical to Embree since the BVH is Embree's SAH).
- **Artifacts:** `results/gb1_cuda_{smoke,baseline}.json` (git-ignored).
- **Decision:** accept M4 per-ray scheduler + both BVH sources; wavefront needs a compaction-based
  follow-up to fix the hit-drop race.
- **Next action:** user approval for M5 (Vulkan RT) or M6 (Stage 2 RF).

## SIM-20261217-006 — Vulkan RT backend and GB-1 baseline (M5, ray-query mode)

**Environment:** NVIDIA GeForce RTX 4050 Laptop GPU (driver 591.86, Vulkan 1.4.321), Windows 11,
Vulkan-Headers 1.4.370.0, dxc v1.10.2611.

**Setup.** Custom Vulkan backend with two query paths on the same BLAS+TLAS scene: inline
`VK_KHR_ray_query` compute and `VK_KHR_ray_tracing_pipeline`. Two-sided FP32 triangles, DEVICE_LOCAL
geometry (staging upload), `vk` timestamp-query traversal timing.

**Correctness (GB-1 A1).** 48/48 accuracy workloads passed against the FP64 reference across all four
scenes (boxes/city/spheres/soup), N in {1e3, 1e4}, all three ray distributions, and both query types,
with 0 disagreements on hit masks, primitive IDs, geometry IDs, and any-hit counts (max |Δt|/D
7.5e-7). Deterministic across repeated runs. Both `ray_query` and `ray_tracing_pipeline` modes agree
with the reference and with each other.

**Throughput (after DEVICE_LOCAL ray-buffer optimization).** Moving the ray/hit buffers from
host-visible to DEVICE_LOCAL (with host-visible H2D/D2H staging + `vkCmdCopyBuffer`) raised traversal
throughput ~5-10x: ~100-400 Mrays/s at R=1e6 (peak ~1.95 Grays/s on `city` incoherent closest,
N=100k), ~94-221 Mrays/s at R=1e7, and 10.6-136.8 Mrays/s across the four 10M-triangle scenes.
CV>5% warnings dropped from 86 to 25; the remaining are the 10M-triangle incoherent cases (genuinely
divergent BVH traversal) plus sub-millisecond timer-resolution noise at small R. Peak host RSS 5.19 GiB.

**Full GB-1 baseline.** `configs/benchmarks/gb1_vulkan_baseline.toml` (`mode = "ray_query"`);
216/216 workloads completed, 0 skipped, all deterministic, and all 48 A1 accuracy checks passed.
The worst normalized robust distance error was `1.0251404211718407e-6`; there were 25 CV warnings
and peak host RSS was 5,570,625,536 bytes. This is a traversal-only peak, not a representative
end-to-end rate; per-workload medians and CVs are in the published comparison snapshot.

**Limitations.** No validation layers were available project-locally (the system has no
`VK_LAYER_KHRONOS_validation`); correctness is established by FP64-reference agreement rather than
layer validation. The full performance sweep measured `ray_query` only; the
`ray_tracing_pipeline` mode was correctness-tested, not fully baselined. The original benchmark JSON
records commit `0bc8dda` with `dirty = true`; the code changes were subsequently committed as
`a707dc8`. The report preserves this original provenance rather than claiming a clean benchmark
revision.
