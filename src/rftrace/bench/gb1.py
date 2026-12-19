"""GB-1 Geometry Benchmark runner (benchmarks/README.md).

Measures build time, upload time, acceleration-structure bytes, traversal-only throughput,
end-to-end throughput, determinism (A2), timing stability (A3), and FP64 accuracy (A1) with
full provenance metadata (A4) and memory-budget safety (A5).
"""

from __future__ import annotations

import datetime as dt
import gc
import json
import math
from pathlib import Path

import numpy as np

from rftrace.backends import BackendRayArrays, EmbreeBackend, RayTracingBackend, get_backend
from rftrace.backends.base import ANY_BYTES_PER_RAY, CLOSEST_BYTES_PER_RAY, batch_size_for_budget
from rftrace.bench.accuracy import GB1_A1_T_REL_TOL, compare_to_reference
from rftrace.bench.config import GB1Config
from rftrace.bench.stats import (
    GB1_A3_CV_THRESHOLD,
    GB1_A3_MIN_RAYS,
    capture_environment,
    find_repo_root,
    git_provenance,
    gpu_state_snapshot,
    host_memory_bytes,
    summarize_times,
)
from rftrace.rays import RayBatch, coherent, incoherent, point_source
from rftrace.reference import intersect
from rftrace.scene import GENERATORS, Scene

RESULT_SCHEMA_VERSION = 1

#: Conservative estimate of peak host bytes per triangle (FP64 scene + FP32 copy + Embree BVH).
EST_HOST_BYTES_PER_TRIANGLE = 320


def generate_gb1_rays(scene: Scene, ray_type: str, n_rays: int, seed: int) -> RayBatch:
    """Deterministic GB-1 ray workload derived from ``scene`` and ``seed``."""
    lo, hi = scene.aabb()
    center = 0.5 * (lo + hi)
    diag = scene.diagonal()
    if ray_type == "coherent":
        # Near-square grid whose pixel count equals n_rays when square, else closest w*h >= n_rays
        h = max(1, int(math.isqrt(n_rays)))
        w = max(1, (n_rays + h - 1) // h)
        eye = center + np.array([-0.6 * diag, -0.3 * diag, 0.25 * diag])
        grid = coherent(eye, center, w, h, fov_y_deg=60.0)
        if len(grid) == n_rays:
            return grid
        return RayBatch(
            grid.origins[:n_rays],
            grid.directions[:n_rays],
            grid.tmin[:n_rays],
            grid.tmax[:n_rays],
        )
    if ray_type == "point_source":
        origin = np.array([center[0], center[1], lo[2] + 0.35 * (hi[2] - lo[2])])
        return point_source(origin, n_rays)
    if ray_type == "incoherent":
        return incoherent(scene.aabb(), n_rays, seed)
    raise ValueError(f"unknown ray_type {ray_type!r}")


def _resolve_coherent_hint(hint: bool | None, ray_type: str) -> bool:
    if hint is not None:
        return hint
    return ray_type == "coherent"


def _estimate_scene_bytes(n_triangles: int) -> int:
    return int(n_triangles) * EST_HOST_BYTES_PER_TRIANGLE


def _run_ray_workload(
    backend: RayTracingBackend,
    scene: Scene,
    rays: RayBatch,
    ray_arrays: BackendRayArrays,
    ray_checksums: dict[str, str],
    *,
    group_name: str,
    scene_type: str,
    target_triangles: int,
    scene_checksums: dict[str, str],
    build_stats: dict[str, object],
    ray_type: str,
    query: str,
    packet_size: int,
    coherent_hint: bool,
    warmup_runs: int,
    measured_runs: int,
    ray_budget_bytes: int,
    run_accuracy: bool,
    ref_cache: dict[tuple[str, int], tuple],
) -> dict[str, object]:
    n_rays = len(rays)
    bytes_per_ray = CLOSEST_BYTES_PER_RAY if query == "closest" else ANY_BYTES_PER_RAY
    batch_sz = batch_size_for_budget(n_rays, bytes_per_ray, ray_budget_bytes)

    # Pre-allocate output buffers once outside the measured loop so traversal_time_s
    # reflects pure native traversal without repeated Python/OS page-fault noise.
    if query == "closest":
        out_buf = {
            "t": np.empty(n_rays, dtype=np.float32),
            "prim_id": np.empty(n_rays, dtype=np.int32),
            "geom_id": np.empty(n_rays, dtype=np.int32),
            "u": np.empty(n_rays, dtype=np.float32),
            "v": np.empty(n_rays, dtype=np.float32),
        }
    else:
        out_buf = np.empty(n_rays, dtype=np.bool_)

    extra = (
        {"packet_size": packet_size, "coherent_hint": coherent_hint}
        if isinstance(backend, EmbreeBackend)
        else {}
    )

    def _exec_once():
        if query == "closest":
            return backend.closest_hit_raw(
                ray_arrays,
                memory_budget_bytes=ray_budget_bytes,
                out=out_buf,
                **extra,
            )
        return backend.any_hit(
            ray_arrays,
            memory_budget_bytes=ray_budget_bytes,
            out=out_buf,
            **extra,
        )

    for _ in range(warmup_runs):
        _exec_once()

    trav_times: list[float] = []
    e2e_times: list[float] = []
    h2d_times: list[float] = []
    d2h_times: list[float] = []
    first_snapshot = None
    deterministic = True
    last_stats = None

    for run_idx in range(measured_runs):
        res, qstats = _exec_once()
        trav_times.append(qstats.traversal_time_s)
        e2e_times.append(qstats.end_to_end_time_s)
        h2d_times.append(qstats.h2d_time_s)
        d2h_times.append(qstats.d2h_time_s)
        last_stats = qstats
        if run_idx == 0:
            if query == "closest":
                first_snapshot = (res["prim_id"].copy(), res["t"].copy())
            else:
                first_snapshot = res.copy()
        elif run_idx == 1 and first_snapshot is not None:
            if query == "closest":
                deterministic = bool(
                    np.array_equal(first_snapshot[0], res["prim_id"])
                    and np.array_equal(first_snapshot[1], res["t"])
                )
            else:
                deterministic = bool(np.array_equal(first_snapshot, res))

    assert last_stats is not None
    trav_sum = summarize_times(trav_times)
    e2e_sum = summarize_times(e2e_times)
    h2d_sum = summarize_times(h2d_times)
    d2h_sum = summarize_times(d2h_times)
    cv_warning = bool(trav_sum.cv > GB1_A3_CV_THRESHOLD and n_rays >= GB1_A3_MIN_RAYS)

    accuracy_dict = None
    if run_accuracy:
        cache_key = (ray_type, n_rays)
        if cache_key not in ref_cache:
            ref_cache[cache_key] = intersect(scene, rays, query="closest", robustness=True)
        ref_hits, ref_rob = ref_cache[cache_key]
        if query == "closest":
            from rftrace.rays import HitBatch

            be_hits = HitBatch(
                t=out_buf["t"],
                prim_id=out_buf["prim_id"],
                geom_id=out_buf["geom_id"],
                u=out_buf["u"],
                v=out_buf["v"],
            )
            acc = compare_to_reference(
                scene, rays, ref_hits, ref_rob, be_hits, t_rel_tol=GB1_A1_T_REL_TOL
            )
        else:
            # For any-hit, compare mask against FP64 reference via closest_hit + any_hit
            be_hits, _ = backend.closest_hit(
                ray_arrays,
                memory_budget_bytes=ray_budget_bytes,
                **extra,
            )
            acc = compare_to_reference(
                scene,
                rays,
                ref_hits,
                ref_rob,
                be_hits,
                backend_any_hit=out_buf,
                t_rel_tol=GB1_A1_T_REL_TOL,
            )
        accuracy_dict = acc.to_dict()

    mem_now = host_memory_bytes()
    return {
        "status": "ok",
        "group": group_name,
        "scene_type": scene_type,
        "target_triangles": target_triangles,
        "actual_triangles": scene.n_triangles,
        "scene_diagonal_m": scene.diagonal(),
        "scene_checksum": scene_checksums["scene"],
        "ray_type": ray_type,
        "ray_count": n_rays,
        "ray_checksum": ray_checksums["rays"],
        "query": query,
        "packet_size": last_stats.packet_size,
        "coherent_hint": last_stats.coherent_hint,
        "num_threads": last_stats.num_threads,
        "batches": last_stats.batches,
        "batch_size_rays": batch_sz,
        "num_hits": last_stats.num_hits,
        "hit_rate": last_stats.num_hits / n_rays if n_rays > 0 else 0.0,
        "deterministic": deterministic,
        "timing_method": last_stats.timing_method,
        "build": build_stats,
        "traversal_s": trav_sum.to_dict(),
        "end_to_end_s": e2e_sum.to_dict(),
        "h2d_s": h2d_sum.to_dict() if any(h2d_times) else None,
        "d2h_s": d2h_sum.to_dict() if any(d2h_times) else None,
        "traversal_mrays_per_s": (n_rays / trav_sum.median_s / 1e6)
        if trav_sum.median_s > 0
        else 0.0,
        "end_to_end_mrays_per_s": (n_rays / e2e_sum.median_s / 1e6)
        if e2e_sum.median_s > 0
        else 0.0,
        "cv_warning": cv_warning,
        "memory": {
            "accel_bytes": build_stats["accel_bytes"],
            "peak_build_bytes": build_stats["peak_build_bytes"],
            "device_peak_bytes": last_stats.device_peak_bytes or None,
            "host_rss_bytes": mem_now["rss_bytes"],
            "host_peak_rss_bytes": mem_now["peak_rss_bytes"],
        },
        "accuracy": accuracy_dict,
    }


def run_gb1(
    config: GB1Config,
    *,
    output_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, object]:
    """Execute a GB-1 benchmark configuration and return the complete result record."""
    repo_root = find_repo_root()
    started_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    gpu_start = gpu_state_snapshot()
    env_record = capture_environment(repo_root, probes=config.capture_probes)
    git_info = git_provenance(repo_root)

    backend = get_backend(config.backend, **config.backend_options)
    capabilities = backend.capabilities()

    def _append_skipped(groups_list, st: str, nt: int, reason: str) -> None:
        for grp in groups_list:
            for rt in grp.ray_types:
                for rc in grp.ray_counts:
                    for q in grp.queries:
                        for pkt in grp.packet_sizes:
                            for ch in grp.coherent_hints:
                                results.append(
                                    {
                                        "status": "skipped",
                                        "skip_reason": reason,
                                        "group": grp.name,
                                        "scene_type": st,
                                        "target_triangles": nt,
                                        "ray_type": rt,
                                        "ray_count": rc,
                                        "query": q,
                                        "packet_size": pkt,
                                        "coherent_hint": _resolve_coherent_hint(ch, rt),
                                    }
                                )

    # Group work items by (scene_type, target_triangles) so each scene is generated and built once
    # per unique scene size instead of rebuilding redundantly across ray counts/queries.
    scene_jobs: dict[tuple[str, int], list[tuple]] = {}
    for grp in config.groups:
        for st in grp.scene_types:
            for nt in grp.triangle_counts:
                key = (st, nt)
                scene_jobs.setdefault(key, []).append(grp)

    results: list[dict[str, object]] = []
    try:
        for (scene_type, target_triangles), groups in scene_jobs.items():
            est_bytes = _estimate_scene_bytes(target_triangles)
            mem_check = host_memory_bytes()
            avail = mem_check["avail_phys_bytes"]
            skip_reason = None
            if est_bytes > config.max_host_memory_bytes:
                skip_reason = (
                    f"estimated host memory {est_bytes / 1024**3:.2f} GiB exceeds "
                    f"max_host_memory_bytes {config.max_host_memory_bytes / 1024**3:.2f} GiB"
                )
            elif avail is not None and est_bytes > int(0.85 * avail):
                skip_reason = (
                    f"estimated host memory {est_bytes / 1024**3:.2f} GiB exceeds "
                    f"85% of available RAM ({avail / 1024**3:.2f} GiB)"
                )

            if skip_reason is not None:
                if verbose:
                    print(f"[SKIP] {scene_type} N={target_triangles}: {skip_reason}")
                _append_skipped(groups, scene_type, target_triangles, skip_reason)
                continue

            if verbose:
                print(f"[SCENE] {scene_type} target_N={target_triangles} ...")
            scene = GENERATORS[scene_type](target_triangles, config.scene_seed)
            scene_cs = scene.checksums()
            try:
                bstats = backend.build(scene).to_dict()
            except RuntimeError as exc:
                msg = f"backend build failed (memory/runtime): {exc}"
                if verbose:
                    print(f"[SKIP] {scene_type} N={target_triangles}: {msg}")
                _append_skipped(groups, scene_type, target_triangles, msg)
                del scene
                gc.collect()
                continue

            if verbose:
                print(
                    f"  built N={scene.n_triangles} tri in {bstats['build_time_s'] * 1e3:.2f} ms "
                    f"(upload {bstats['upload_time_s'] * 1e3:.2f} ms, "
                    f"accel {bstats['accel_bytes'] / 1024**2:.2f} MiB)"
                )

            ray_cache: dict[tuple[str, int], tuple[RayBatch, BackendRayArrays, dict[str, str]]] = {}
            ref_cache: dict[tuple[str, int], tuple] = {}

            for grp in groups:
                for rt in grp.ray_types:
                    for rc in grp.ray_counts:
                        rkey = (rt, rc)
                        if rkey not in ray_cache:
                            rays = generate_gb1_rays(scene, rt, rc, config.ray_seed)
                            ray_arrays = BackendRayArrays.from_ray_batch(rays)
                            ray_cs = rays.checksums()
                            ray_cache[rkey] = (rays, ray_arrays, ray_cs)
                        rays, ray_arrays, ray_cs = ray_cache[rkey]

                        for q in grp.queries:
                            for pkt in grp.packet_sizes:
                                for ch in grp.coherent_hints:
                                    coh = _resolve_coherent_hint(ch, rt)
                                    do_acc = (
                                        grp.check_accuracy
                                        and target_triangles <= config.accuracy_max_triangles
                                        and rc <= config.accuracy_max_rays
                                    )
                                    rec = _run_ray_workload(
                                        backend,
                                        scene,
                                        rays,
                                        ray_arrays,
                                        ray_cs,
                                        group_name=grp.name,
                                        scene_type=scene_type,
                                        target_triangles=target_triangles,
                                        scene_checksums=scene_cs,
                                        build_stats=bstats,
                                        ray_type=rt,
                                        query=q,
                                        packet_size=pkt,
                                        coherent_hint=coh,
                                        warmup_runs=config.warmup_runs,
                                        measured_runs=config.measured_runs,
                                        ray_budget_bytes=config.ray_budget_bytes,
                                        run_accuracy=do_acc,
                                        ref_cache=ref_cache,
                                    )
                                    results.append(rec)
                                    if verbose:
                                        acc_str = ""
                                        if rec["accuracy"] is not None:
                                            a = rec["accuracy"]
                                            acc_str = (
                                                f" A1={'PASS' if a['passed_a1'] else 'FAIL'}"
                                                f"(max={a['robust_max_dt_over_d']:.1e})"
                                            )
                                        cv_flag = " [CV>5%!]" if rec["cv_warning"] else ""
                                        print(
                                            f"  [{grp.name}] {rt:12s} R={rc:>8d} {q:7s} "
                                            f"p{pkt} coh={int(coh)} "
                                            f"med={rec['traversal_s']['median_s'] * 1e3:7.2f} ms "
                                            f"{rec['traversal_mrays_per_s']:6.2f} Mrays/s "
                                            f"CV={rec['traversal_s']['cv'] * 100:4.1f}%{cv_flag}"
                                            f"{acc_str}"
                                        )

            # Release per-scene caches and BVH before moving to the next (potentially large) scene
            ray_cache.clear()
            ref_cache.clear()
            backend.clear()
            del scene
            gc.collect()
    finally:
        backend.clear()

    finished_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    gpu_end = gpu_state_snapshot()
    final_mem = host_memory_bytes()

    ok_recs = [r for r in results if r["status"] == "ok"]
    acc_recs = [r for r in ok_recs if r.get("accuracy") is not None]
    summary = {
        "total_workloads": len(results),
        "completed": len(ok_recs),
        "skipped": sum(1 for r in results if r["status"] == "skipped"),
        "all_deterministic": all(r["deterministic"] for r in ok_recs),
        "accuracy_checked": len(acc_recs),
        "accuracy_all_passed": all(r["accuracy"]["passed_a1"] for r in acc_recs),
        "cv_warnings": sum(1 for r in ok_recs if r["cv_warning"]),
        "host_peak_rss_bytes": final_mem["peak_rss_bytes"],
    }

    timing_method = (
        ok_recs[0]["timing_method"]
        if ok_recs
        else (
            "cudaEventElapsedTime"
            if capabilities.device_type == "gpu"
            else "std::chrono::steady_clock"
        )
    )
    payload: dict[str, object] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "benchmark": config.benchmark,
        "started_at": started_at,
        "finished_at": finished_at,
        "git": git_info,
        "config": config.to_dict(),
        "precision": {"backend": capabilities.precision, "reference": "fp64"},
        "timing_method": {"traversal": timing_method, "end_to_end": "std::chrono::steady_clock"},
        "backend_capabilities": capabilities.to_dict(),
        "environment": env_record,
        "gpu_state_start": gpu_start,
        "gpu_state_end": gpu_end,
        "summary": summary,
        "results": results,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        if verbose:
            print(f"\nWrote {len(results)} records to {out}")

    return payload
