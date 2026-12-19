"""Interactive 3D HTML (Plotly WebGL) and Wavefront OBJ export for scenes and ray traces."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rftrace.rays.batch import HitBatch, RayBatch
from rftrace.scene.scene import Scene

_HEX_PALETTE = [
    "#697682",  # geom 0 (e.g. ground): slate
    "#d68244",  # geom 1 (e.g. buildings): terracotta
    "#4894c6",  # geom 2: blue
    "#76b26c",  # geom 3: green
    "#c06c98",  # geom 4: mauve
    "#dab64e",  # geom 5: ochre
]


def _sample_indices(total: int, max_items: int | None) -> np.ndarray:
    if max_items is None or total <= max_items:
        return np.arange(total, dtype=np.int64)
    if max_items <= 0:
        return np.empty(0, dtype=np.int64)
    return np.linspace(0, total - 1, num=max_items, dtype=np.int64)


def _segment_arrays(
    starts: np.ndarray, ends: np.ndarray
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Interleave ``(K, 3)`` segment endpoints with ``None`` breaks for Plotly 3D line traces."""
    k = len(starts)
    if k == 0:
        return [], [], []
    # Shape (K, 3, 3) -> [start, end, NaN] per segment, then convert NaN to None
    buf = np.full((k, 3, 3), np.nan, dtype=np.float64)
    buf[:, 0, :] = starts
    buf[:, 1, :] = ends
    flat = buf.reshape(-1, 3)
    return (
        [None if np.isnan(v) else float(v) for v in flat[:, 0]],
        [None if np.isnan(v) else float(v) for v in flat[:, 1]],
        [None if np.isnan(v) else float(v) for v in flat[:, 2]],
    )


def export_plotly_html(
    scene: Scene,
    rays: RayBatch,
    hits: HitBatch,
    path: str | Path,
    *,
    max_rays: int = 1000,
    max_triangles: int | None = 200_000,
    miss_length: float | None = None,
    show_misses: bool = True,
    title: str | None = None,
    include_plotlyjs: bool | str = True,
) -> Path:
    """Write a standalone interactive 3D WebGL HTML view of ``scene``, ``rays``, and ``hits``.

    Requires ``plotly`` (optional extra ``rftrace[viz]``). Uses ``aspectmode='data'`` so metric
    proportions are preserved without stretching.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "export_plotly_html requires plotly (install with `pip install plotly==7.2.0`)"
        ) from exc

    if len(rays) != len(hits):
        raise ValueError("rays and hits must have the same length")
    if max_triangles is not None and scene.n_triangles > max_triangles:
        raise ValueError(
            f"scene has {scene.n_triangles} triangles (> max_triangles={max_triangles}); "
            "pass a higher limit or max_triangles=None to force export"
        )

    fig = go.Figure()
    verts = scene.mesh.vertices
    faces = scene.mesh.faces
    unique_gids = np.unique(scene.geom_ids)

    for gid in unique_gids:
        mask = scene.geom_ids == gid
        sub_faces = faces[mask]
        label = (
            scene.materials[gid]
            if 0 <= int(gid) < len(scene.materials) and len(scene.materials) > 1
            else f"geom_{int(gid)}"
        )
        color = _HEX_PALETTE[int(gid) % len(_HEX_PALETTE)]
        fig.add_trace(
            go.Mesh3d(
                x=verts[:, 0],
                y=verts[:, 1],
                z=verts[:, 2],
                i=sub_faces[:, 0],
                j=sub_faces[:, 1],
                k=sub_faces[:, 2],
                name=f"{label} (geom {int(gid)}, {int(mask.sum())} tri)",
                color=color,
                opacity=0.88,
                flatshading=True,
                lighting={"ambient": 0.55, "diffuse": 0.75, "specular": 0.15},
                showlegend=True,
                hoverinfo="name",
            )
        )

    idx = _sample_indices(len(rays), max_rays)
    sub_o = rays.origins[idx]
    sub_d = rays.directions[idx]
    sub_hit = hits.hit[idx]
    sub_t = hits.t[idx]

    hit_idx = idx[sub_hit]
    if hit_idx.size:
        hit_o = sub_o[sub_hit]
        hit_p = hit_o + sub_t[sub_hit, None] * sub_d[sub_hit]
        hx, hy, hz = _segment_arrays(hit_o, hit_p)
        fig.add_trace(
            go.Scatter3d(
                x=hx,
                y=hy,
                z=hz,
                mode="lines",
                name=f"Hit rays ({hit_idx.size} shown)",
                line={"color": "#16a34a", "width": 2},
                hoverinfo="skip",
            )
        )
        hover = [
            f"ray {int(r)}<br>t = {float(hits.t[r]):.4f} m<br>"
            f"geom_id = {int(hits.geom_id[r])}, prim_id = {int(hits.prim_id[r])}<br>"
            f"(u, v) = ({float(hits.u[r]):.4f}, {float(hits.v[r]):.4f})"
            for r in hit_idx
        ]
        fig.add_trace(
            go.Scatter3d(
                x=hit_p[:, 0],
                y=hit_p[:, 1],
                z=hit_p[:, 2],
                mode="markers",
                name=f"Hit points ({hit_idx.size})",
                marker={"size": 3, "color": "#f59e0b"},
                text=hover,
                hoverinfo="text",
            )
        )

    miss_mask = ~sub_hit
    if show_misses and np.any(miss_mask):
        default_len = 0.5 * scene.diagonal() if scene.n_triangles else 10.0
        mlen = float(miss_length) if miss_length is not None else default_len
        miss_o = sub_o[miss_mask]
        finite_tmax = np.isfinite(rays.tmax[idx[miss_mask]])
        seg_len = np.where(finite_tmax, rays.tmax[idx[miss_mask]], mlen)
        miss_p = miss_o + seg_len[:, None] * sub_d[miss_mask]
        mx, my, mz = _segment_arrays(miss_o, miss_p)
        fig.add_trace(
            go.Scatter3d(
                x=mx,
                y=my,
                z=mz,
                mode="lines",
                name=f"Miss rays ({int(miss_mask.sum())} shown)",
                line={"color": "rgba(220, 38, 38, 0.35)", "width": 1.5},
                visible="legendonly",
                hoverinfo="skip",
            )
        )

    # Show unique ray origins (helpful for point-source / coherent camera eye)
    if len(sub_o):
        unique_o = np.unique(np.round(sub_o, 6), axis=0)
        if len(unique_o) <= 32:
            fig.add_trace(
                go.Scatter3d(
                    x=unique_o[:, 0],
                    y=unique_o[:, 1],
                    z=unique_o[:, 2],
                    mode="markers",
                    name=f"Ray origin(s) ({len(unique_o)})",
                    marker={"size": 5, "color": "#2563eb", "symbol": "diamond"},
                )
            )

    gen = scene.metadata.get("generator", "scene")
    fig_title = title or (
        f"RFTrace 3D — {gen} ({scene.n_triangles} tri, {int(hits.hit.sum())}/{len(rays)} ray hits)"
    )
    fig.update_layout(
        title=fig_title,
        scene={
            "aspectmode": "data",
            "xaxis_title": "X (m)",
            "yaxis_title": "Y (m)",
            "zaxis_title": "Z (m)",
        },
        legend={"itemsizing": "constant"},
        margin={"l": 0, "r": 0, "t": 44, "b": 0},
    )

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs=include_plotlyjs, full_html=True)
    return out


def export_obj(
    scene: Scene,
    rays: RayBatch | None,
    hits: HitBatch | None,
    path: str | Path,
    *,
    max_rays: int = 2000,
    miss_length: float | None = None,
) -> Path:
    """Export ``scene`` (grouped by ``geom_id``) and optional ray hit segments as Wavefront OBJ."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = out.with_suffix(".mtl")

    mtl_lines = [
        "# RFTrace materials",
        "newmtl geom_0\nKd 0.41 0.46 0.51",
        "newmtl geom_1\nKd 0.84 0.51 0.27",
        "newmtl geom_default\nKd 0.46 0.65 0.78",
        "newmtl ray_hit\nKd 0.09 0.64 0.29",
        "newmtl ray_miss\nKd 0.86 0.15 0.15",
    ]
    mtl_path.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8", newline="\n")

    lines = [f"# RFTrace OBJ export ({scene.n_triangles} triangles)", f"mtllib {mtl_path.name}"]
    for vx, vy, vz in scene.mesh.vertices:
        lines.append(f"v {vx:.9g} {vy:.9g} {vz:.9g}")

    for gid in np.unique(scene.geom_ids):
        mat = f"geom_{int(gid)}" if int(gid) in (0, 1) else "geom_default"
        lines.append(f"g geom_{int(gid)}")
        lines.append(f"usemtl {mat}")
        for a, b, c in scene.mesh.faces[scene.geom_ids == gid]:
            lines.append(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}")

    if rays is not None and hits is not None and len(rays):
        if len(rays) != len(hits):
            raise ValueError("rays and hits must have the same length")
        idx = _sample_indices(len(rays), max_rays)
        v_offset = scene.mesh.n_vertices + 1
        mlen = float(miss_length) if miss_length is not None else 0.5 * scene.diagonal()
        hit_segs: list[tuple[int, int]] = []
        miss_segs: list[tuple[int, int]] = []
        for r in idx:
            o = rays.origins[r]
            is_hit = bool(hits.hit[r])
            dist = (
                float(hits.t[r])
                if is_hit
                else (float(rays.tmax[r]) if np.isfinite(rays.tmax[r]) else mlen)
            )
            p = o + dist * rays.directions[r]
            lines.append(f"v {o[0]:.9g} {o[1]:.9g} {o[2]:.9g}")
            lines.append(f"v {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}")
            pair = (v_offset, v_offset + 1)
            v_offset += 2
            (hit_segs if is_hit else miss_segs).append(pair)
        if hit_segs:
            lines += ["g rays_hit", "usemtl ray_hit", *(f"l {a} {b}" for a, b in hit_segs)]
        if miss_segs:
            lines += ["g rays_miss", "usemtl ray_miss", *(f"l {a} {b}" for a, b in miss_segs)]

    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out
