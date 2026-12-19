# RFTrace

Reproducible geometry ray-tracing benchmarks comparing Embree, NVIDIA OptiX, Vulkan RT,
and custom CUDA traversal. RF propagation physics are planned, but not implemented yet.

> **Status:** M1–M5 geometry and backend work is complete. The comparison is geometry traversal
> only; it does not measure RF propagation accuracy or cross-vendor GPU performance. M6–M8 add
> RF physics and remain planned. See [`ROADMAP.md`](ROADMAP.md) and
> [`docs/context.md`](docs/context.md).

The full four-backend comparison report is generated locally by `scripts/make_report.py`
(a DOCX is not committed to the repository). The report is built from the sanitized, versioned
benchmark snapshots in [`data/benchmarks/`](data/benchmarks/README.md).

## Documentation map

| Document | Purpose |
|---|---|
| [`PROJECT.md`](PROJECT.md) | Vision, scope, proposed architecture, open decisions |
| [`ROADMAP.md`](ROADMAP.md) | Planned milestones and dependencies |
| [`CHANGELOG.md`](CHANGELOG.md) | Completed changes |
| [`docs/context.md`](docs/context.md) | Current implementation snapshot |
| [`docs/decisions.md`](docs/decisions.md) | Approved architecture decisions (ADRs) |
| [`docs/geometry.md`](docs/geometry.md) | Geometry data contracts and intersection conventions |
| [`docs/environment.md`](docs/environment.md) | System dependencies, versions, and Windows-specific hazards |
| [`docs/validation-plan.md`](docs/validation-plan.md) | Validation strategy, reference cases, tolerances |
| [`docs/reports/`](docs/reports/README.md) | Four-backend geometry comparison report |
| [`data/benchmarks/`](data/benchmarks/README.md) | Sanitized benchmark snapshots and provenance |
| [`LICENSE`](LICENSE) | MIT License for RFTrace project code and documentation |
| [`docs/models/`](docs/models/README.md) | Physical-model registry |
| [`benchmarks/`](benchmarks/README.md) | Benchmark definitions and methodology |

## Development environment (native Windows 11 — ADR-005)

System prerequisites (Visual Studio 2022 C++ tools and CUDA Toolkit 13.1 Update 1) are **not**
installed by project scripts; Vulkan headers and DXC are fetched project-locally. See
[`docs/environment.md`](docs/environment.md) for required versions and verified state.

### Python environment (project-local, never global)

PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv                                    # once
.\.venv\Scripts\python.exe -m pip install -r requirements\lock-windows-py312.txt
.\.venv\Scripts\Activate.ps1                              # optional; may need execution-policy approval
```

Git Bash equivalent: `py -3.12 -m venv .venv && source .venv/Scripts/activate`.

`pyproject.toml` holds the canonical (pinned) dependency list; the lock file is the exact
environment. After changing dependencies, regenerate it:

```powershell
.\.venv\Scripts\python.exe -m pip freeze --exclude-editable > requirements\lock-windows-py312.txt
```

(then restore the header comment). The venv's bundled pip (25.0.1) is used as-is; upgrading pip
is optional and not part of the lock.

Never install into the global Python or modify the system `PATH`.

### Third-party SDKs (project-local, ADR-008)

```powershell
.\.venv\Scripts\python.exe scripts\fetch_third_party.py          # Embree, OptiX headers, Vulkan-Headers, DXC
```

Downloads into git-ignored `third_party\downloads\` and extracts there. URLs, versions,
SHA-256 hashes, and verified licenses are pinned in [`third_party/manifest.json`](third_party/manifest.json);
a fetch whose hash (or license files) differs from the manifest fails and is not extracted.
The OptiX headers are under the NVIDIA SDK license and must not be committed. Third-party
licenses remain separate from the project license; see `third_party/manifest.json`.

### Visual Studio developer environment

Native builds need MSVC/CMake/Ninja (and nvcc) from a VS 2022 developer environment. Rather
than modifying `PATH`, run commands through the helper, which locates VS with `vswhere`,
captures `vcvars64.bat`, and applies it to the child process only:

```powershell
.\.venv\Scripts\python.exe scripts\vsdev.py cmake --version
```

### Build native extensions (ADR-009)

After fetching third-party SDKs, build and editable-install the native modules inside the VS
developer environment (no global `PATH` changes):

```powershell
.\.venv\Scripts\python.exe scripts\vsdev.py .\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
```

Or build directly with CMake presets (shallow `build\<preset>` for `LongPathsEnabled=0`):

```powershell
.\.venv\Scripts\python.exe scripts\vsdev.py cmake --preset win-release
.\.venv\Scripts\python.exe scripts\vsdev.py cmake --build --preset win-release
```

### Tests & benchmarks

```powershell
.\.venv\Scripts\python.exe -m pytest                     # unit + validation (includes 2 documented CUDA xfails)
.\.venv\Scripts\python.exe -m pytest -m "not gpu"          # CPU-only subset
.\.venv\Scripts\python.exe -m pytest tests\validation\test_vg06_characterization.py -s   # V-G-06 FP32-input tables
.\.venv\Scripts\python.exe -m pytest tests\validation\test_vg06_backends.py -s           # V-G-06 Embree vs OptiX tables
.\.venv\Scripts\python.exe benchmarks\gb1.py configs\benchmarks\gb1_embree_smoke.toml    # quick Embree GB-1 smoke
.\.venv\Scripts\python.exe benchmarks\gb1.py configs\benchmarks\gb1_optix_smoke.toml     # quick OptiX GB-1 smoke
.\.venv\Scripts\python.exe benchmarks\gb1.py configs\benchmarks\gb1_cuda_smoke.toml      # quick custom CUDA GB-1 smoke
.\.venv\Scripts\python.exe benchmarks\gb1.py configs\benchmarks\gb1_vulkan_smoke.toml    # quick Vulkan RT GB-1 smoke
.\.venv\Scripts\python.exe benchmarks\gb1.py configs\benchmarks\gb1_embree_baseline.toml --out results\gb1_embree_baseline.json
.\.venv\Scripts\python.exe benchmarks\gb1.py configs\benchmarks\gb1_optix_baseline.toml --out results\gb1_optix_baseline.json
.\.venv\Scripts\python.exe benchmarks\gb1.py configs\benchmarks\gb1_cuda_baseline.toml --out results\gb1_cuda_baseline.json
.\.venv\Scripts\python.exe benchmarks\gb1.py configs\benchmarks\gb1_vulkan_baseline.toml --out results\gb1_vulkan_baseline.json
```

### Comparison report and data

The comparison DOCX is generated locally from the sanitized snapshots; it is not committed to
the repository (keep it out of version control to avoid binary churn). No local GPU is needed to
regenerate it:

```powershell
.\.venv\Scripts\python.exe -m pip install "rftrace[report]"
.\.venv\Scripts\python.exe scripts\make_report.py
```

To refresh the public snapshots from original local `results\gb1_*_baseline.json` captures,
run `scripts\publish_benchmark_data.py` before generating the report. That exporter removes
machine-local paths and probe details while preserving benchmark records and relevant provenance.

### Visualization (3D HTML, OBJ, and camera PNG)

```powershell
.\.venv\Scripts\python.exe scripts\visualize.py --scene city --triangles 600 --rays point_source --ray-count 400 --out-html results\viz_city.html --open
.\.venv\Scripts\python.exe scripts\visualize.py --scene city --triangles 600 --rays coherent --width 640 --height 480 --out-png results\viz_city_cam.png
```

### Verify

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py --probes           # add --json results\env.json for a record
.\.venv\Scripts\python.exe -m ruff check . ; .\.venv\Scripts\python.exe -m ruff format --check .
```

`--probes` builds and runs small CUDA, Vulkan, OptiX, and Embree programs in a temporary
directory (OptiX needs the CUDA toolkit; OptiX/Embree need `fetch_third_party.py` first).

## License

RFTrace project code and documentation are released under the MIT License (`LICENSE`). This does not
change the licenses or redistribution terms of external SDKs and dependencies; in particular,
OptiX SDK headers are fetched locally and are not included in the repository.
