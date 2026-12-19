#!/usr/bin/env python3
"""Build the four-backend RFTrace geometry comparison DOCX from published data."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKENDS = ("embree", "optix", "cuda", "vulkan")
LABELS = {
    "embree": "Embree 4.4.1",
    "optix": "NVIDIA OptiX 9.1",
    "cuda": "Custom CUDA",
    "vulkan": "Vulkan RT (ray query)",
}
COLORS = {
    "embree": "#275D6B",
    "optix": "#D36B45",
    "cuda": "#6B8E62",
    "vulkan": "#D3A63B",
}
DATA_DIR = REPO_ROOT / "data" / "benchmarks"
ASSET_DIR = REPO_ROOT / "results" / "comparison_report_assets"

WorkloadKey = tuple[str, str, int, str, str, int]


def _load_backend(backend: str, data_dir: Path) -> dict[str, Any]:
    path = data_dir / f"gb1_{backend}_baseline.json.gz"
    if not path.is_file():
        raise FileNotFoundError(f"missing published baseline snapshot: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return json.load(source)


def _workload_key(record: dict[str, Any]) -> WorkloadKey:
    return (
        record["group"],
        record["scene_type"],
        record["target_triangles"],
        record["ray_type"],
        record["query"],
        record["ray_count"],
    )


def _matched_records(
    datasets: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[WorkloadKey, dict[str, Any]]], list[WorkloadKey]]:
    indexes: dict[str, dict[WorkloadKey, dict[str, Any]]] = {}
    for backend, dataset in datasets.items():
        indexes[backend] = {
            _workload_key(record): record
            for record in dataset["results"]
            if record.get("status") == "ok"
            and record.get("group") in {"scene_scaling", "ray_scaling"}
        }
    common = sorted(set.intersection(*(set(index) for index in indexes.values())))
    for key in common:
        records = [indexes[backend][key] for backend in BACKENDS]
        scene_hashes = {record["scene_checksum"] for record in records}
        ray_hashes = {record["ray_checksum"] for record in records}
        actual_triangles = {record["actual_triangles"] for record in records}
        if len(scene_hashes) != 1 or len(ray_hashes) != 1 or len(actual_triangles) != 1:
            raise ValueError(f"matched workload inputs differ across backends: {key}")
    return indexes, common


def _accuracy_summary(dataset: dict[str, Any]) -> dict[str, Any]:
    records = [item["accuracy"] for item in dataset["results"] if item.get("accuracy")]
    if not records:
        return {"count": 0, "passed": False}
    robust_disagreements = sum(
        item[key]
        for item in records
        for key in (
            "robust_hit_miss_disagreements",
            "robust_prim_id_disagreements",
            "robust_geom_id_disagreements",
            "robust_t_violations",
            "any_hit_robust_disagreements",
        )
    )
    return {
        "count": len(records),
        "passed": all(item["passed_a1"] for item in records),
        "max_robust_dt_over_d": max(item["robust_max_dt_over_d"] for item in records),
        "max_robust_p99_dt_over_d": max(item["robust_p99_dt_over_d"] for item in records),
        "robust_disagreements": robust_disagreements,
        "non_robust_disagreements": sum(item["non_robust_disagreements"] for item in records),
    }


def _ratio(record: dict[str, Any], metric: str) -> float | None:
    value = record.get(metric)
    return float(value) if value is not None else None


def _cv(record: dict[str, Any], timer: str = "traversal_s") -> float | None:
    summary = record.get(timer)
    if isinstance(summary, dict):
        value = summary.get("cv")
        return float(value) if value is not None else None
    return None


def _format_rate(value: float | None, cv: float | None = None) -> str:
    if value is None:
        return "n/a"
    suffix = "*" if cv is not None and cv > 0.05 else ""
    return f"{value:,.1f}{suffix}"


def _scene_for_render(scene_name: str, triangle_count: int):
    from rftrace.scene import GENERATORS

    return GENERATORS[scene_name](triangle_count, seed=42)


def _trace_camera_png(scene_name: str, path: Path, width: int = 640, height: int = 440) -> Path:
    from rftrace.backends import EmbreeBackend
    from rftrace.rays import coherent
    from rftrace.viz.render import render_camera_image, write_png

    counts = {"boxes": 2000, "city": 600, "spheres": 2000, "soup": 3000}
    scene = _scene_for_render(scene_name, counts[scene_name])
    lo, hi = scene.aabb()
    center = 0.5 * (lo + hi)
    diag = scene.diagonal()
    eye = center + np.array([-0.55 * diag, -0.35 * diag, 0.28 * diag])
    rays = coherent(eye, center, width, height, fov_y_deg=55.0)
    with EmbreeBackend(robust=True) as backend:
        backend.build(scene)
        hits, _ = backend.closest_hit(rays)
    write_png(path, render_camera_image(scene, rays, hits, width, height, mode="shaded"))
    return path


def _trace_trajectory_png(path: Path) -> Path:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from rftrace.backends import EmbreeBackend
    from rftrace.rays import point_source

    scene = _scene_for_render("city", 600)
    lo, hi = scene.aabb()
    center = 0.5 * (lo + hi)
    diag = scene.diagonal()
    origin = np.array([center[0] - 0.25 * diag, center[1], lo[2] + 0.12 * diag])
    count = 180
    max_distance = 1.25 * diag
    rays = point_source(origin, count, tmax=max_distance)
    with EmbreeBackend(robust=True) as backend:
        backend.build(scene)
        hits, _ = backend.closest_hit(rays)

    endpoints = rays.origins + rays.directions * max_distance
    endpoints[hits.hit] = rays.origins[hits.hit] + (
        rays.directions[hits.hit] * hits.t[hits.hit, None]
    )
    plt.rcParams.update({"figure.dpi": 150, "font.size": 8})
    fig = plt.figure(figsize=(7.0, 4.4), facecolor="#F7F5EF")
    ax = fig.add_subplot(111, projection="3d", facecolor="#F7F5EF")
    triangles = scene.mesh.vertices[scene.mesh.faces]
    surface = Poly3DCollection(
        triangles,
        facecolor="#89989A",
        edgecolor="none",
        alpha=0.12,
        zsort="average",
    )
    ax.add_collection3d(surface)
    hit_colors = "#D36B45"
    miss_colors = "#275D6B"
    for index, endpoint in enumerate(endpoints):
        color = hit_colors if hits.hit[index] else miss_colors
        ax.plot(
            [origin[0], endpoint[0]],
            [origin[1], endpoint[1]],
            [origin[2], endpoint[2]],
            color=color,
            alpha=0.58,
            linewidth=0.8,
        )
    if np.any(hits.hit):
        ax.scatter(
            endpoints[hits.hit, 0],
            endpoints[hits.hit, 1],
            endpoints[hits.hit, 2],
            color=hit_colors,
            s=7,
            depthshade=False,
        )
    ax.scatter(*origin, color="#D3A63B", s=36, marker="o", depthshade=False)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 1e-6))
    ax.view_init(elev=28, azim=-58)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(
        f"Point-source ray paths in the city scene ({int(hits.hit.sum())}/{count} hit)",
        pad=10,
    )
    ax.text2D(
        0.02,
        0.02,
        "Orange = hit path/end point   Blue = miss path   Gold = source",
        transform=ax.transAxes,
        color="#28383C",
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return path


def _make_charts(
    plt,
    indexes: dict[str, dict[WorkloadKey, dict[str, Any]]],
    output_dir: Path,
) -> dict[str, Path]:
    palette = COLORS
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.facecolor": "#F7F5EF",
            "figure.facecolor": "#F7F5EF",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    paths: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for backend in BACKENDS:
        records = [
            record
            for key, record in indexes[backend].items()
            if key[0] == "scene_scaling"
            and key[1] == "city"
            and key[3:5] == ("incoherent", "closest")
            and key[5] == 1_000_000
        ]
        records.sort(key=lambda item: item["actual_triangles"])
        ax.plot(
            [item["actual_triangles"] for item in records],
            [item["traversal_mrays_per_s"] for item in records],
            marker="o",
            linewidth=2,
            color=palette[backend],
            label=LABELS[backend],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual triangles")
    ax.set_ylabel("Traversal throughput (Mrays/s)")
    ax.set_title("City, incoherent closest-hit, 1M rays")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    paths["throughput_scaling"] = output_dir / "throughput_scaling.png"
    fig.savefig(paths["throughput_scaling"])
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6), sharey=True)
    categories = ("coherent", "point_source", "incoherent")
    for axis, query in zip(axes, ("closest", "any"), strict=True):
        x = np.arange(len(categories))
        width = 0.18
        for i, backend in enumerate(BACKENDS):
            values = []
            for ray_type in categories:
                key = (
                    "scene_scaling",
                    "city",
                    100_000,
                    ray_type,
                    query,
                    1_000_000,
                )
                record = indexes[backend].get(key)
                values.append(record["traversal_mrays_per_s"] if record else float("nan"))
            axis.bar(
                x + (i - 1.5) * width,
                values,
                width,
                color=palette[backend],
                label=LABELS[backend],
            )
        axis.set_xticks(x, ("Coherent", "Point source", "Incoherent"))
        axis.set_yscale("log")
        axis.set_title(f"{query.replace('_', ' ').title()} query")
        axis.grid(axis="y", which="major")
    axes[0].set_ylabel("Traversal throughput (Mrays/s)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("City, 100k triangles, 1M rays", y=0.96)
    fig.tight_layout(rect=(0, 0.16, 1, 0.90))
    paths["distribution_comparison"] = output_dir / "distribution_comparison.png"
    fig.savefig(paths["distribution_comparison"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    key = ("scene_scaling", "city", 100_000, "incoherent", "closest", 1_000_000)
    x = np.arange(len(BACKENDS))
    width = 0.36
    for offset, metric, label, color in (
        (0, "traversal_mrays_per_s", "Traversal only", "#275D6B"),
        (width, "end_to_end_mrays_per_s", "End to end", "#D36B45"),
    ):
        values = [indexes[backend][key].get(metric) or float("nan") for backend in BACKENDS]
        ax.bar(x + offset, values, width, label=label, color=color)
    ax.set_xticks(x + width / 2, ("Embree", "OptiX", "CUDA", "Vulkan"))
    ax.set_yscale("log")
    ax.set_ylabel("Throughput (Mrays/s)")
    ax.set_title("City, 100k triangles, incoherent closest, 1M rays")
    ax.legend(frameon=False)
    ax.grid(axis="y", which="major")
    fig.tight_layout()
    paths["end_to_end"] = output_dir / "end_to_end.png"
    fig.savefig(paths["end_to_end"])
    plt.close(fig)
    return paths


def _add_table(doc, headers: list[str], rows: Iterable[Iterable[Any]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    for cell, text in zip(table.rows[0].cells, headers, strict=True):
        cell.text = str(text)
    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row, strict=True):
            cell.text = str(value)


def _backend_version(dataset: dict[str, Any]) -> str:
    caps = dataset["backend_capabilities"]
    details = caps.get("detail", "")
    if caps["backend_name"] == "embree":
        return f"Embree {caps.get('backend_version', '4.4.1')}; 16-thread host"
    if caps["backend_name"] == "optix":
        return f"OptiX {caps.get('backend_version', '9.1.0')}; {details}"
    if caps["backend_name"] == "cuda":
        return f"Custom CUDA; {details}"
    return f"Vulkan RT; {details}"


def _build_document(data_dir: Path, output: Path, asset_dir: Path) -> dict[str, Any]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from docx import Document
        from docx.enum.section import WD_ORIENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Inches, Pt
    except ImportError as exc:
        raise RuntimeError(
            f"missing report dependency: {exc}; install with pip install 'rftrace[report]'"
        ) from exc

    datasets = {backend: _load_backend(backend, data_dir) for backend in BACKENDS}
    indexes, common = _matched_records(datasets)
    if len(common) != 168:
        raise ValueError(f"expected 168 matched GB-1 workloads, found {len(common)}")

    asset_dir.mkdir(parents=True, exist_ok=True)
    camera_images = {
        scene: _trace_camera_png(scene, asset_dir / f"camera_{scene}.png")
        for scene in ("city", "boxes", "spheres", "soup")
    }
    trajectory_image = _trace_trajectory_png(asset_dir / "city_point_source_trajectories.png")
    charts = _make_charts(plt, indexes, asset_dir)

    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.55)
    section.right_margin = Inches(0.55)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(9)
    doc.core_properties.title = "RFTrace Geometry Backend Comparison"
    doc.core_properties.subject = "GB-1 geometry traversal benchmark across four backends"
    doc.core_properties.author = "RFTrace"
    doc.core_properties.keywords = "Embree, OptiX, CUDA, Vulkan RT, ray tracing, GB-1"

    heading = doc.add_heading("RFTrace", 0)
    heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
    subtitle = doc.add_paragraph("A four-backend geometry traversal comparison")
    subtitle.style = "Subtitle"
    doc.add_paragraph("Embree 4.4.1 · NVIDIA OptiX 9.1 · custom CUDA traversal · Vulkan RT")
    doc.add_paragraph(
        "Scope: deterministic triangle-intersection workloads on synthetic geometry. This report "
        "compares traversal implementations; it does not claim end-to-end RF propagation accuracy "
        "or cross-vendor GPU performance."
    )
    doc.add_paragraph(
        "Report generated from the published, sanitized GB-1 snapshots. Dataset regeneration and "
        "interpretation notes are in data/benchmarks/README.md and benchmarks/README.md."
    )

    doc.add_heading("1. Executive readout", level=1)
    doc.add_paragraph(
        f"The baselines contain {sum(datasets[b]['summary']['completed'] for b in BACKENDS)} "
        f"completed backend-workloads in total. Comparison is restricted to {len(common)} matched "
        "scene-scaling and ray-scaling workloads; all four backends have identical scene and ray "
        "checksums for every matched key. Each backend passed its 48 GB-1 A1 accuracy checks and "
        "reported deterministic output."
    )
    doc.add_paragraph(
        "There is no universal winner in this matrix: the ranking depends on scene size, ray "
        "coherence, query type, and whether the metric includes host/device transfers and "
        "synchronization. Use the fixed-workload tables and distributions below rather than "
        "comparing each backend's best observed peak."
    )

    doc.add_heading("2. Platforms and run coverage", level=1)
    _add_table(
        doc,
        [
            "Backend",
            "Execution path",
            "Completed / total",
            "Skipped",
            "A1",
            "CV warnings",
            "Run source metadata",
        ],
        [
            (
                LABELS[backend],
                _backend_version(datasets[backend]),
                f"{datasets[backend]['summary']['completed']} / "
                f"{datasets[backend]['summary']['total_workloads']}",
                datasets[backend]["summary"]["skipped"],
                f"{_accuracy_summary(datasets[backend])['count']}/48 pass",
                datasets[backend]["summary"]["cv_warnings"],
                f"{datasets[backend]['git'].get('commit', 'unknown')[:7]}, "
                f"dirty={datasets[backend]['git'].get('dirty', 'unknown')}",
            )
            for backend in BACKENDS
        ],
    )
    doc.add_paragraph(
        "All runs used one Windows laptop with an Intel Core i7-13620H and NVIDIA GeForce RTX 4050 "
        "Laptop GPU (6 GiB, compute capability 8.9). The three GPU backends therefore use the same "
        "physical GPU; this is not a multi-vendor Vulkan evaluation. Embree's 264 records include "
        "an additional packet-width study; the GPU datasets contain 216 records each."
    )
    doc.add_paragraph(
        "The raw capture metadata marks the OptiX, custom CUDA, and Vulkan runs as dirty working "
        "trees. Commit IDs and dirty flags are preserved in the sanitized data; "
        "the report does not "
        "represent those runs as clean, exactly pinned source revisions."
    )
    doc.add_paragraph(
        "Configuration note: the matched Embree results use the 16-thread, packet_size=1 path; "
        "Embree's separate packet study is not mixed into the cross-backend rows. CUDA results use "
        "the per-ray megakernel with an Embree-exported SAH BVH. The full Vulkan timing sweep uses "
        "VK_KHR_ray_query; the ray-tracing-pipeline mode was correctness-tested but not separately "
        "baselined."
    )

    doc.add_heading("3. Workloads and measurement rules", level=1)
    _add_table(
        doc,
        ["Axis", "Values used"],
        [
            ("Scenes", "boxes, city, spheres, soup; deterministic generators"),
            ("Triangle scale", "1e3 to 1e7 target triangles"),
            (
                "Ray distributions",
                "coherent camera grid; point_source from one point; incoherent origins/directions",
            ),
            ("Queries", "closest hit and any-hit occlusion"),
            ("Ray counts", "1e4 to 1e7; workload-dependent"),
            ("Precision", "FP32 backend traversal; FP64 reference for accuracy checks"),
            (
                "Repetitions",
                "3 warmups and 10 measured runs; throughput is based on median query time",
            ),
        ],
    )
    doc.add_paragraph(
        "Traversal-only GPU throughput measures device traversal. End-to-end throughput includes "
        "the synchronous backend query path, including its host/device staging, submission, "
        "synchronization, and readback behavior. Embree's end-to-end call is CPU-side. These are "
        "useful but distinct metrics; table rows keep them separate."
    )
    doc.add_paragraph(
        "An asterisk in throughput tables marks a workload with traversal-time CV > 5%. "
        "CV warnings "
        "remain visible rather than being averaged away. Short workloads and WDDM scheduling noise "
        "can produce high CV; the report does not use those records alone to claim a ranking."
    )

    doc.add_heading("4. Scene views and ray paths", level=1)
    for scene, caption in (
        ("city", "City block proxy: street-grid buildings and ground."),
        ("boxes", "Boxes: randomly placed, rotated, scaled boxes."),
        ("spheres", "Spheres: tessellated icospheres."),
        ("soup", "Triangle soup: independent random triangles with high overlap."),
    ):
        doc.add_picture(str(camera_images[scene]), width=Inches(7.6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_picture(str(trajectory_image), width=Inches(7.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph(
        "Actual point-source trajectories in the city scene: orange paths/endpoints hit geometry, "
        "blue paths miss, and gold marks the source. This is a visualization workload, not a GB-1 "
        "performance sample."
    )
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("5. Accuracy and determinism", level=1)
    _add_table(
        doc,
        [
            "Backend",
            "A1 workloads",
            "All pass",
            "Max robust |Δt|/D",
            "Max p99 |Δt|/D",
            "Robust disagreements",
            "Non-robust disagreements",
        ],
        [
            (
                LABELS[backend],
                f"{_accuracy_summary(datasets[backend])['count']}/48",
                _accuracy_summary(datasets[backend])["passed"],
                f"{_accuracy_summary(datasets[backend])['max_robust_dt_over_d']:.3e}",
                f"{_accuracy_summary(datasets[backend])['max_robust_p99_dt_over_d']:.3e}",
                _accuracy_summary(datasets[backend])["robust_disagreements"],
                _accuracy_summary(datasets[backend])["non_robust_disagreements"],
            )
            for backend in BACKENDS
        ],
    )
    doc.add_paragraph(
        "A1 requires robust-ray hit/miss, primitive/geometry ID, any-hit, and normalized distance "
        "agreement against the FP64 reference, using |Δt| ≤ 1e-5·D. All four recorded baselines "
        "passed all 48 accuracy workloads, with zero robust and non-robust disagreements. This "
        "does not replace separate edge-watertightness or numerical-stress characterization."
    )

    doc.add_heading("6. Scaling with scene size", level=1)
    doc.add_picture(str(charts["throughput_scaling"]), width=Inches(8.2))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(
        "Fixed comparison slice: city scene, incoherent closest-hit, R = 1,000,000. The curves use "
        "only matched GB-1 records and show traversal-only throughput."
    )
    rows = []
    for scene in ("boxes", "city", "spheres", "soup"):
        key = ("scene_scaling", scene, 10_000_000, "incoherent", "closest", 1_000_000)
        cells: list[Any] = [scene, "10M", "incoherent", "closest"]
        for backend in BACKENDS:
            record = indexes[backend].get(key)
            cells.append(
                _format_rate(
                    _ratio(record, "traversal_mrays_per_s") if record else None,
                    _cv(record) if record else None,
                )
            )
        rows.append(cells)
    _add_table(
        doc,
        ["Scene", "N", "Rays", "Query", *[LABELS[b] for b in BACKENDS]],
        rows,
    )
    doc.add_paragraph(
        "These 10M-triangle values expose substantial scene sensitivity, especially for incoherent "
        "rays. They are single fixed workload tuples, not backend peak rates."
    )

    doc.add_heading("7. Ray distribution and query type", level=1)
    doc.add_picture(str(charts["distribution_comparison"]), width=Inches(8.6))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    rows = []
    for ray_type in ("coherent", "point_source", "incoherent"):
        for query in ("closest", "any"):
            key = ("scene_scaling", "city", 100_000, ray_type, query, 1_000_000)
            values: list[Any] = ["city", "100k", "1M", ray_type, query]
            for backend in BACKENDS:
                record = indexes[backend][key]
                values.append(
                    _format_rate(
                        _ratio(record, "traversal_mrays_per_s"),
                        _cv(record),
                    )
                )
            rows.append(values)
    _add_table(
        doc,
        [
            "Scene",
            "N",
            "R",
            "Distribution",
            "Query",
            *[LABELS[b] for b in BACKENDS],
        ],
        rows,
    )
    doc.add_paragraph(
        "Point-source rays share one origin and use deterministic Fibonacci-sphere directions. "
        "Coherent rays form a pinhole camera grid. Incoherent rays use randomized origins and "
        "directions. Closest-hit returns the nearest surface; any-hit answers occlusion and may "
        "terminate on the first accepted intersection."
    )

    doc.add_heading("8. Traversal versus end-to-end", level=1)
    doc.add_picture(str(charts["end_to_end"]), width=Inches(7.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    key = ("scene_scaling", "city", 100_000, "incoherent", "closest", 1_000_000)
    _add_table(
        doc,
        ["Backend", "Traversal Mrays/s", "Traversal CV", "End-to-end Mrays/s", "E2E CV"],
        [
            (
                LABELS[backend],
                _format_rate(
                    _ratio(indexes[backend][key], "traversal_mrays_per_s"),
                    _cv(indexes[backend][key]),
                ),
                f"{_cv(indexes[backend][key]) * 100:.1f}%",
                _format_rate(
                    _ratio(indexes[backend][key], "end_to_end_mrays_per_s"),
                    _cv(indexes[backend][key], "end_to_end_s"),
                ),
                (
                    f"{_cv(indexes[backend][key], 'end_to_end_s') * 100:.1f}%"
                    if _cv(indexes[backend][key], "end_to_end_s") is not None
                    else "n/a"
                ),
            )
            for backend in BACKENDS
        ],
    )
    doc.add_paragraph(
        "This example is intentionally fixed to one workload. The gap between traversal-only and "
        "end-to-end rates shows why RT-core/kernel throughput alone does not predict a synchronous "
        "host-call rate. GPU end-to-end results include each backend's transfer and "
        "synchronization "
        "design; they should not be conflated with the device-only chart."
    )

    doc.add_heading("9. Acceleration memory and validation gaps", level=1)
    key = ("scene_scaling", "city", 10_000_000, "coherent", "closest", 1_000_000)
    _add_table(
        doc,
        ["Backend", "Acceleration bytes", "Device peak bytes"],
        [
            (
                LABELS[backend],
                f"{indexes[backend][key]['build'].get('accel_bytes', 0):,}",
                (
                    f"{indexes[backend][key]['memory'].get('device_peak_bytes'):,}"
                    if indexes[backend][key]["memory"].get("device_peak_bytes") is not None
                    else "not reported"
                ),
            )
            for backend in BACKENDS
        ],
    )
    doc.add_paragraph(
        "Per-query build time is not instrumented consistently across all four backends, so it is "
        "omitted rather than treating unreported zero values as measurements. "
        "Acceleration-structure "
        "and device-memory figures are context, not a strict build-algorithm ranking: backends use "
        "different APIs and structures. Embree and OptiX have dedicated zero-leak watertightness "
        "results. Custom CUDA uses Möller–Trumbore "
        "and has a documented shared-edge leak rate of about 9% on the box test. Vulkan has no "
        "dedicated V-G-07 run recorded. V-G-06 stress characterization covers Embree and OptiX; "
        "CUDA and Vulkan remain uncharacterized in that matrix."
    )

    doc.add_heading("10. Scope and interpretation limits", level=1)
    for text in (
        (
            "Geometry only: no Friis/free-space path loss, Fresnel reflection, transmission, "
            "diffraction, antenna model, or MIMO channel results are measured."
        ),
        (
            "One GPU model and one host: performance portability to AMD/Intel and scaling to "
            "other hardware remain untested."
        ),
        (
            "Vulkan performance means ray-query mode in this dataset; pipeline correctness is "
            "tested, but its full GB-1 throughput is not."
        ),
        (
            "The CUDA wavefront scheduler is a known incorrect implementation and is excluded; "
            "reported CUDA results use the validated per-ray scheduler."
        ),
        (
            "All four baselines have CV warnings. Asterisks identify CV > 5% in selected tables; "
            "interpret results with the per-run spread, not only the median."
        ),
        (
            "Three GPU baseline captures report dirty working trees. The exact source state is "
            "not identified by commit hash alone."
        ),
        (
            "The full local baseline JSON files are not part of the public package; the committed "
            "snapshots are sanitized derivatives that retain workload records and run provenance."
        ),
    ):
        doc.add_paragraph(text, style="List Bullet")
    doc.add_paragraph(
        "The next RF physics milestones (M6–M8) are planned separately. They are not required to "
        "interpret this geometry-traversal comparison."
    )

    footer = section.footer.paragraphs[0]
    footer.text = "RFTrace · Geometry traversal study · MIT-licensed project"
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    return {
        "output": output,
        "matched_workloads": len(common),
        "camera_images": camera_images,
        "trajectory_image": trajectory_image,
        "charts": charts,
        "datasets": datasets,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "docs" / "reports" / "geometry-backend-comparison.docx",
    )
    parser.add_argument("--asset-dir", type=Path, default=ASSET_DIR)
    args = parser.parse_args()

    try:
        result = _build_document(args.data_dir, args.out, args.asset_dir)
    except (FileNotFoundError, ValueError, RuntimeError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"Wrote {result['output']}")
    print(f"Matched workloads: {result['matched_workloads']}")
    print(f"Embedded images: {len(result['camera_images']) + 1 + len(result['charts'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
