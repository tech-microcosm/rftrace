# Published GB-1 data

The four `gb1_*_baseline.json.gz` files are deterministic gzip snapshots derived from the local
GB-1 baseline captures. They retain every workload record, timing samples/statistics, accuracy
data, checksums, run summaries, configuration, backend metadata, and the original Git commit/dirty
flags. Machine-local executable/SDK paths, full probe output, and user-specific power-plan details
are omitted.

The exact source JSON SHA-256 is recorded in each snapshot's `source_artifact` object. This lets
the original local artifact be identified without publishing absolute paths. The snapshots preserve
the original run metadata, including `dirty = true` for OptiX, custom CUDA, and Vulkan; those runs
must not be described as having a clean, exactly pinned source tree.

Regenerate snapshots when the four source captures exist under `results/`:

```powershell
.\.venv\Scripts\python.exe scripts\publish_benchmark_data.py
```

The public report reads only these sanitized files and can be regenerated without the original
capture files:

```powershell
.\.venv\Scripts\python.exe -m pip install "rftrace[report]"
.\.venv\Scripts\python.exe scripts\make_report.py
```

The full benchmark definitions and interpretation rules are in [`../../benchmarks/README.md`](../../benchmarks/README.md).
