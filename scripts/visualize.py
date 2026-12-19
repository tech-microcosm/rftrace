#!/usr/bin/env python3
"""Visualize an RFTrace synthetic scene and ray trace (interactive 3D HTML, camera PNG, OBJ).

Examples:
    .venv/Scripts/python.exe scripts/visualize.py --scene city --triangles 500 \\
        --rays point_source --ray-count 400 --out-html results/viz_city.html --open
    .venv/Scripts/python.exe scripts/visualize.py --scene boxes --triangles 1000 \\
        --rays coherent --width 640 --height 480 --out-png results/viz_boxes.png
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

from rftrace.backends import get_backend
from rftrace.rays import coherent, incoherent, point_source
from rftrace.reference import intersect
from rftrace.scene import GENERATORS
from rftrace.viz import export_obj, export_plotly_html, render_camera_png


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scene", choices=sorted(GENERATORS), default="city")
    parser.add_argument("--triangles", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--rays", choices=("coherent", "point_source", "incoherent"), default="point_source"
    )
    parser.add_argument("--ray-count", type=int, default=400)
    parser.add_argument("--width", type=int, default=320, help="Camera width for coherent rays")
    parser.add_argument("--height", type=int, default=240, help="Camera height for coherent rays")
    parser.add_argument("--backend", choices=("embree", "optix", "reference"), default="embree")
    parser.add_argument("--out-html", type=Path, default=Path("results/viz.html"))
    parser.add_argument("--out-png", type=Path, default=None)
    parser.add_argument("--out-obj", type=Path, default=None)
    parser.add_argument("--max-rays", type=int, default=1000)
    parser.add_argument("--png-mode", choices=("shaded", "depth", "geom_id"), default="shaded")
    parser.add_argument("--open", action="store_true", help="Open the HTML output in browser")
    args = parser.parse_args()

    scene = GENERATORS[args.scene](args.triangles, args.seed)
    lo, hi = scene.aabb()
    center = 0.5 * (lo + hi)
    diag = scene.diagonal()

    if args.rays == "coherent":
        w, h = args.width, args.height
        eye = center + np.array([-0.55 * diag, -0.35 * diag, 0.28 * diag])
        rays = coherent(eye, center, w, h, fov_y_deg=55.0)
    elif args.rays == "point_source":
        origin = np.array([center[0], center[1], lo[2] + 0.35 * (hi[2] - lo[2])])
        rays = point_source(origin, args.ray_count)
    else:
        rays = incoherent(scene.aabb(), args.ray_count, args.seed + 1)

    if args.backend in ("embree", "optix"):
        with get_backend(args.backend) as be:
            be.build(scene)
            hits, stats = be.closest_hit(rays)
        print(
            f"Traced {len(rays)} rays on {scene.n_triangles} triangles with {args.backend} "
            f"({int(hits.hit.sum())} hits, {stats.traversal_time_s * 1e3:.2f} ms)"
        )
    else:
        hits = intersect(scene, rays)
        print(
            f"Traced {len(rays)} rays on {scene.n_triangles} triangles with FP64 reference "
            f"({int(hits.hit.sum())} hits)"
        )

    if args.out_html is not None:
        html = export_plotly_html(scene, rays, hits, args.out_html, max_rays=args.max_rays)
        print(f"Wrote interactive 3D HTML: {html}")
        if args.open and sys.platform == "win32":
            os.startfile(str(html.resolve()))

    if args.out_png is not None:
        if args.rays != "coherent":
            raise SystemExit(f"--out-png requires --rays coherent (pinhole grid); got {args.rays}")
        png = render_camera_png(
            scene, rays, hits, args.width, args.height, args.out_png, mode=args.png_mode
        )
        print(f"Wrote camera PNG: {png}")

    if args.out_obj is not None:
        obj = export_obj(scene, rays, hits, args.out_obj, max_rays=args.max_rays)
        print(f"Wrote Wavefront OBJ: {obj}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
