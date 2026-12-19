# Development Environment and System Dependencies

Primary (and only) environment: **native Windows 11** (ADR-005). Values below were measured
on 2026-12-06/07 with `scripts/check_env.py --probes`; re-measure rather than editing by hand.

## 1. Host (verified)

| Item | Value |
|---|---|
| OS | Windows 11 Pro 26H2, build 10.0.26300.9974 |
| CPU | 13th Gen Intel Core i7-13620H, 16 logical CPUs (AVX2; no AVX-512) |
| RAM | 64 GiB (63.7 GiB visible). The earlier "≈32 GiB" entry was wrong (`GlobalMemoryStatusEx`, `Win32_PhysicalMemory`) |
| Power / scheduling | AC, power plan "Acer"; HAGS registry value not set (OS default); `TdrDelay` not set (default 2 s); `LongPathsEnabled = 0` |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, CC 8.9 (Ada), 20 SMs, 6141 MiB, 24 MiB L2, 96-bit bus; WDDM (TCC not available on GeForce) |
| Driver | 591.86 (max CUDA 13.1) |

## 2. Toolchain

| Tool | Status | Version / location |
|---|---|---|
| Visual Studio 2022 Community + Build Tools | Installed | 17.14.16 (MSVC toolset 14.44.35207, `cl` 19.44.35217); `scripts/vsdev.py` selects Build Tools (the instance with the CMake component) |
| Windows SDK | Installed | 10.0.26100.0 |
| CMake | Installed (bundled with Build Tools, not on PATH) | 3.31.6-msvc6 — `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin` |
| Ninja | Installed (bundled, not on PATH) | 1.12.1 — `...\CommonExtensions\Microsoft\CMake\Ninja` |
| Python | Installed (python.org) | 3.12.10, `py -3.12` launcher available |
| Git for Windows | Installed | 2.53.0.windows.2; system `core.autocrlf=true` (overridden per-repo by `.gitattributes`) |
| CUDA Toolkit | Installed | 13.1 Update 1 (`13.1.1`, `nvcc` V13.1.115) — `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1` (`CUDA_PATH`); driver API 13010, runtime 13010; verified with MSVC 14.44 + CMake 3.31.6 + Ninja 1.12.1 (`-arch=sm_89`, kernel round trip `ok`) |
| Vulkan SDK | **Not installed** | Needed for M5; Vulkan runtime/loader present (`vulkan-1.dll`, instance 1.4.321) |
| Embree | Fetched (project-local) | 4.4.1 (`embree-4.4.1.x64.windows.zip`, SHA-256 `5aa1fa31…336fdf8f` = GitHub digest; Apache-2.0); probe OK (version 40401) |
| OptiX headers | Fetched (project-local) | 9.1.0 (`OPTIX_ABI_VERSION` 118; SHA-256 `1899c049…69ce3d08`; NVIDIA SDK license, not redistributable); probe OK (RT-core v30, 1-tri GAS built) |
| Nsight Systems / Compute | Installed | Nsight Systems 2025.5.2, Nsight Compute 2025.4.1 (`C:\Program Files\NVIDIA Corporation\`) |

The VS developer environment (`vcvars64.bat` or "Developer PowerShell for VS 2022") is required
for MSVC/Ninja/CUDA builds. Do not modify the global `PATH`; project scripts locate tools
explicitly: `scripts/vsdev.py` finds VS via `vswhere.exe` and applies `vcvars64.bat` to child
processes only.

### Installing CUDA Toolkit 13.1 Update 1 (user, administrator)

Verified 2026-12-06 on NVIDIA's site: `cuda_13.1.1_windows.exe` (local installer, 2.5 GB,
published 2025-12-23; MD5 `FBF4E503ADCE456837C87079E07A98B9` per NVIDIA's `md5sum.txt`); VS 2022
17.x is supported; 13.x needs driver ≥ 580; since 13.1 the Windows driver is no longer bundled.
13.1 Update 2 (April 2026, cuBLAS fixes only, same compiler 13.1.115) also exists; ADR-006 pins U1.
Silent install of only the required subpackages (no `Display.Driver`), from PowerShell:

```powershell
$exe  = "$env:USERPROFILE\Downloads\cuda_13.1.1_windows.exe"
(Get-FileHash $exe -Algorithm MD5).Hash   # FBF4E503ADCE456837C87079E07A98B9
$pkgs = 'nvcc_13.1','cudart_13.1','cuobjdump_13.1','nvdisasm_13.1','nvprune_13.1','cuxxfilt_13.1',
        'nvrtc_13.1','nvrtc_dev_13.1','nvjitlink_13.1','nvfatbin_13.1','nvtx_13.1','thrust_13.1',
        'cupti_13.1','cuda_profiler_api_13.1','compute_sanitizer_13.1','sanitizer_13.1','nvml_dev_13.1',
        'opencl_13.1','cublas_13.1','cublas_dev_13.1','cufft_13.1','cufft_dev_13.1','curand_13.1',
        'curand_dev_13.1','cusolver_13.1','cusolver_dev_13.1','cusparse_13.1','cusparse_dev_13.1',
        'npp_13.1','npp_dev_13.1','nvjpeg_13.1','nvjpeg_dev_13.1',
        'visual_studio_integration_13.1','nsight_systems_13.1','nsight_compute_13.1'
Start-Process -FilePath $exe -ArgumentList (@('-s') + $pkgs + @('-n')) -Verb RunAs -Wait   # UAC
```

GUI alternative: Custom (Advanced); keep CUDA Runtime/Development, Visual Studio Integration,
Nsight Systems, Nsight Compute; deselect any driver, PhysX, and GeForce/NVIDIA App components.
Verify with `scripts/check_env.py --probes` (nvcc release, `CUDA_PATH`, `cuda_probe`, OptiX probe).

## 3. Ray-tracing runtime availability on Windows

| Capability | Status | Evidence |
|---|---|---|
| CUDA | Driver 591.86 (CUDA ≤ 13.1) + CUDA Toolkit 13.1.1 (`nvcc` V13.1.115); driver API 13010, runtime 13010; kernel round trip `ok` (`-arch=sm_89`), CMake+Ninja build `ok` | `nvidia-smi`, `check_env.py --probes` (`cuda_probe.cu`) |
| OptiX | Officially supported by driver 591.86; `nvoptix.dll` in DriverStore exports `optixQueryFunctionTable`; `optixInit`, `optixDeviceContextCreate`, and 1-triangle GAS build succeed (ABI 118, RT-core v30, 2304 B GAS) | `check_env.py --probes` (`optix_probe.cpp`) |
| Vulkan RT | NVIDIA ICD 591.86 exposes `VK_KHR_acceleration_structure`, `VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_query`, `VK_KHR_ray_tracing_maintenance1`, `VK_KHR_ray_tracing_position_fetch`, `VK_NV_ray_tracing_invocation_reorder` (+ NV cluster/partitioned AS); Vulkan 1.4.325. The loader also enumerates Intel UHD and three Mesa Dozen (D3D12-layered) devices, so backends must select the native NVIDIA device explicitly | `vk_probe.c` (device list matches `vulkaninfo --summary`) |

## 4. Windows-specific hazards and required practices

- **TDR watchdog:** WDDM resets the GPU if a single submission runs longer than the timeout
  (default ≈2 s). Kernels/launches must be batched to stay well below it. Changing `TdrDelay`
  is a registry (system) change and requires explicit approval.
- **Timing noise:** the GPU also drives the desktop. Record power source (AC/battery), Windows
  power plan, Hardware-Accelerated GPU Scheduling setting, and GPU clocks/temperature with
  every benchmark.
- **CUDA ↔ driver ↔ MSVC compatibility:** never use a CUDA toolkit newer than the driver's
  CUDA capability (OptiX JIT goes through the driver). VS 2022 17.x is supported by CUDA 13.1.
- **MAX_PATH:** `LongPathsEnabled = 0`. Keep build trees shallow (e.g. `build\<preset>`).
- **Line endings:** enforced by `.gitattributes` (LF for sources; CRLF for `.bat`/`.cmd`/`.ps1`).
- **PowerShell execution policy** may block `.venv\Scripts\Activate.ps1`; invoking
  `.venv\Scripts\python.exe` directly is always valid.
- **Windows Defender** real-time scanning can slow builds; exclusions are a user decision.
- Never share a `.venv` between Windows and WSL.

## 5. Historical: WSL2 assessment (2026-12-06, superseded by ADR-005)

Measured in WSL 2.5.9 / Ubuntu 24.04 on the same machine: CUDA 12.6 worked (kernel round trip
OK); OptiX was **not usable** (`/usr/lib/wsl/lib/libnvoptix.so.1` is a DXCore shim without
`optixQueryFunctionTable`; NVIDIA documents only an unofficial driver-store workaround); Vulkan
saw only Mesa llvmpipe (CPU). Linux NVIDIA compute packages installed inside WSL also shadowed
`libcuda.so`. These findings motivated the move to native Windows.
