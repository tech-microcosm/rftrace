"""RFTrace: GPU ray-tracing benchmarks and a deterministic RF propagation engine.

M1 provides the backend-neutral geometry foundation (FP64, CPU, NumPy):

- :mod:`rftrace.scene` — triangle meshes, scenes, deterministic synthetic generators.
- :mod:`rftrace.rays` — ray/hit batches and ray generators.
- :mod:`rftrace.reference` — FP64 brute-force and analytic intersection references.
- :mod:`rftrace.util` — provenance helpers (array checksums).

Data contracts and intersection conventions: ``docs/geometry.md``.
"""

__version__ = "0.0.0"
