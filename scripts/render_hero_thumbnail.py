#!/usr/bin/env python3
"""Render a 16:9 hero thumbnail from a real RFTrace ray-tracing run (v3).

Ground-plane (top-down) view: the city is a faint footprint and every ray is
drawn in front of it, so the ray fan is always visible. Hit paths are warm
orange with gold endpoints; miss paths are cyan. The origin dot is gold.
No AI generation: geometry and ray data come from the actual simulation.

Usage:
    .venv\\Scripts\\python.exe scripts\\render_hero_thumbnail.py [--out <png-path>]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "results" / "rftrace_hero_v3.png"

WIDTH = 1920
HEIGHT = 1080
FIG_W = 12.8
FIG_H = 7.2


def _render(out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Circle

    from rftrace.backends import EmbreeBackend
    from rftrace.rays import point_source
    from rftrace.scene import GENERATORS

    scene = GENERATORS["city"](600, seed=42)
    lo, hi = scene.aabb()
    center = 0.5 * (lo + hi)
    diag = scene.diagonal()

    origin = np.array([center[0] - 0.16 * diag, center[1], lo[2] + 0.10 * diag])
    count = 220
    max_distance = 1.25 * diag
    rays = point_source(origin, count, tmax=max_distance)
    with EmbreeBackend(robust=True) as backend:
        backend.build(scene)
        hits, _ = backend.closest_hit(rays)

    endpoints = rays.origins + rays.directions * max_distance
    hit = hits.hit
    endpoints[hit] = rays.origins[hit] + rays.directions[hit] * hits.t[hit, None]

    bg = "#0B1220"
    gold = "#FFC95E"
    hit_color = "#FFA26E"
    miss_color = "#63E2F2"

    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": bg,
            "savefig.facecolor": bg,
            "font.family": "DejaVu Sans",
        }
    )
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=150)
    ax = fig.add_subplot(111)

    # Faint city footprint (building tops + walls projected onto the ground plane).
    triangles = scene.mesh.vertices[scene.mesh.faces]
    ax.add_collection(
        PolyCollection(
            triangles[:, :, :2],
            facecolor="#12202A",
            edgecolor="#3A5A68",
            linewidths=0.35,
            alpha=0.85,
            zorder=1,
        )
    )
    # Ground grid.
    grid = np.linspace(lo[0], hi[0], 9)
    for g in grid:
        ax.plot([g, g], [lo[1], hi[1]], color="#1C3140", linewidth=0.7, zorder=2)
        ax.plot([lo[0], hi[0]], [g, g], color="#1C3140", linewidth=0.7, zorder=2)

    # Rays (always in front of the footprint).
    for index in range(count):
        endpoint = endpoints[index]
        color = hit_color if hit[index] else miss_color
        alpha = 1.0 if hit[index] else 0.78
        linewidth = 4.2 if hit[index] else 2.4
        ax.plot(
            [origin[0], endpoint[0]],
            [origin[1], endpoint[1]],
            color=color,
            alpha=alpha,
            linewidth=linewidth,
            zorder=3,
        )
    if np.any(hit):
        ax.scatter(
            endpoints[hit, 0],
            endpoints[hit, 1],
            color=gold,
            s=34,
            marker="o",
            alpha=1.0,
            zorder=4,
        )
    # Source glow.
    ax.add_patch(
        Circle(
            (origin[0], origin[1]),
            radius=0.045 * diag,
            color="#FFC95E",
            alpha=0.28,
            zorder=5,
        )
    )
    ax.add_patch(
        Circle(
            (origin[0], origin[1]),
            radius=0.018 * diag,
            color="#FFC95E",
            alpha=0.55,
            zorder=5,
        )
    )
    ax.scatter(*origin[:2], color="#FFEDC2", s=130, marker="o", zorder=6)
    ax.scatter(*origin[:2], color="#FFC95E", s=64, marker="o", zorder=6)

    ax.set_axis_off()
    ax.set_facecolor(bg)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=bg)
    plt.close(fig)
    return out


def _post_process(path: Path) -> Path:
    try:
        from PIL import Image, ImageDraw, ImageFilter
    except ImportError:
        return path
    img = Image.open(path).convert("RGB")
    overlay = Image.new("RGB", img.size, "#0B1220")
    glow = ImageDraw.Draw(overlay)
    cx, cy = img.width * 0.40, img.height * 0.52
    glow.ellipse(
        [
            cx - img.width * 0.45,
            cy - img.height * 0.45,
            cx + img.width * 0.45,
            cy + img.height * 0.45,
        ],
        fill="#1E3348",
    )
    overlay = overlay.filter(ImageFilter.GaussianBlur(160))
    img = Image.blend(img, overlay, 0.35)
    mask = Image.new("L", img.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle([0, 0, img.width, img.height], fill=255)
    draw.ellipse(
        [-img.width * 0.12, -img.height * 0.12, img.width * 1.12, img.height * 1.12],
        fill=170,
    )
    mask = mask.filter(ImageFilter.GaussianBlur(100))
    vignette = Image.new("RGB", img.size, (2, 6, 14))
    img = Image.composite(img, vignette, mask)
    img.save(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    rendered = _render(args.out)
    result = _post_process(rendered)
    print(f"Wrote {result} ({result.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
