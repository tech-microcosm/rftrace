"""Unit tests for 3D HTML, OBJ, and pinhole camera PNG visualization utilities."""

import struct

import pytest

from rftrace.backends import EmbreeBackend
from rftrace.rays import coherent, point_source
from rftrace.scene import boxes, city
from rftrace.viz import export_obj, export_plotly_html, render_camera_png


def test_render_camera_png_modes(tmp_path):
    scene = city(200, seed=1)
    lo, hi = scene.aabb()
    center = 0.5 * (lo + hi)
    diag = scene.diagonal()
    rays = coherent(center + [-0.6 * diag, -0.3 * diag, 0.25 * diag], center, 32, 24)
    with EmbreeBackend() as be:
        be.build(scene)
        hits, _ = be.closest_hit(rays)

    for mode in ("shaded", "depth", "geom_id"):
        out = render_camera_png(scene, rays, hits, 32, 24, tmp_path / f"{mode}.png", mode=mode)
        raw = out.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        w, h = struct.unpack(">II", raw[16:24])
        assert (w, h) == (32, 24)


def test_export_plotly_html_and_obj(tmp_path):
    scene = boxes(120, seed=3)
    rays = point_source([0.0, 0.0, 0.0], 80)
    with EmbreeBackend() as be:
        be.build(scene)
        hits, _ = be.closest_hit(rays)

    html = export_plotly_html(scene, rays, hits, tmp_path / "scene.html", max_rays=50)
    text = html.read_text(encoding="utf-8")
    assert html.is_file() and "plotly" in text.lower()
    assert '"aspectmode":"data"' in text.replace(" ", "")

    obj = export_obj(scene, rays, hits, tmp_path / "scene.obj", max_rays=50)
    obj_text = obj.read_text(encoding="utf-8")
    assert obj.is_file() and obj.with_suffix(".mtl").is_file()
    assert "\nf " in obj_text and "\nl " in obj_text

    with pytest.raises(ValueError, match="max_triangles"):
        export_plotly_html(scene, rays, hits, tmp_path / "fail.html", max_triangles=10)
