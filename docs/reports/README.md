# Reports

## Geometry backend comparison

The four-backend comparison DOCX (Embree 4.4.1, NVIDIA OptiX 9.1, custom CUDA traversal, and
Vulkan RT on GB-1 geometry workloads) is generated locally; the DOCX itself is **not** committed
to the repository (see `.gitignore`). The sanitized data it reads from is committed under
`data/benchmarks/`.

The report is deliberately scoped to triangle traversal. It does not benchmark RF propagation
physics, and it does not establish performance on AMD or Intel GPUs. The complete Vulkan
performance sweep uses `VK_KHR_ray_query`; `VK_KHR_ray_tracing_pipeline` was correctness-tested
but not separately baselined.

The comparison uses 168 matched scene-scaling and ray-scaling workloads with identical scene and
ray checksums across all four backends. It separates traversal-only throughput from end-to-end
throughput and reports CV warnings. The source baseline metadata marks the OptiX, custom CUDA, and
Vulkan runs as captured from dirty working trees; this provenance limitation is disclosed in the
report.

Generate the DOCX from the sanitized, versioned snapshots with:

```powershell
.\.venv\Scripts\python.exe -m pip install "rftrace[report]"
.\.venv\Scripts\python.exe scripts\make_report.py
```

Snapshot provenance and regeneration instructions: [`../../data/benchmarks/README.md`](../../data/benchmarks/README.md).
