"""Pure-Python pinhole camera rasterizer for ray-traced scenes (PNG output, zero extra deps)."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Literal

import numpy as np

from rftrace.rays.batch import HitBatch, RayBatch
from rftrace.scene.scene import Scene

_PALETTE = np.array(
    [
        [105, 118, 130],  # geom 0 (e.g. ground): slate gray
        [214, 130, 68],  # geom 1 (e.g. buildings): warm terracotta
        [72, 148, 198],  # geom 2: steel blue
        [118, 178, 108],  # geom 3: sage green
        [192, 108, 152],  # geom 4: mauve
        [218, 182, 78],  # geom 5: ochre
    ],
    dtype=np.float64,
)
_SKY = np.array([228, 238, 248], dtype=np.uint8)


def write_png(path: str | Path, rgb: np.ndarray) -> Path:
    """Write an ``(H, W, 3)`` uint8 RGB array to a PNG file using stdlib ``zlib``."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"rgb must have shape (H, W, 3), got {arr.shape}")
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[row].tobytes() for row in range(h))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        body = tag + payload
        return (
            struct.pack(">I", len(payload))
            + body
            + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8-bit RGB
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, 6))
        + _chunk(b"IEND", b"")
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png)
    return out


def render_camera_image(
    scene: Scene,
    rays: RayBatch,
    hits: HitBatch,
    width: int,
    height: int,
    *,
    mode: Literal["shaded", "depth", "geom_id"] = "shaded",
    max_distance: float | None = None,
) -> np.ndarray:
    """Shade a ``coherent(eye, look_at, width, height)`` trace into an ``(H, W, 3)`` uint8 image."""
    if width < 1 or height < 1 or len(rays) != width * height or len(hits) != width * height:
        raise ValueError("len(rays) and len(hits) must equal width * height")
    if mode not in ("shaded", "depth", "geom_id"):
        raise ValueError(f"unknown mode {mode!r}")

    img = np.broadcast_to(_SKY, (height * width, 3)).copy()
    hit_mask = hits.hit
    if not np.any(hit_mask):
        return img.reshape(height, width, 3)

    if mode == "depth":
        d = hits.t[hit_mask]
        hi = float(max_distance) if max_distance is not None else float(np.max(d))
        lo = float(np.min(d))
        span = max(hi - lo, 1e-12)
        u = np.clip(1.0 - (d - lo) / span, 0.0, 1.0)
        # Near = bright warm yellow, far = deep navy
        rgb = np.column_stack(
            [
                255.0 * (0.12 + 0.88 * u**0.8),
                255.0 * (0.16 + 0.72 * u**1.4),
                255.0 * (0.35 + 0.30 * (1.0 - np.abs(2.0 * u - 1.0))),
            ]
        )
        img[hit_mask] = np.clip(rgb, 0, 255).astype(np.uint8)
        return img.reshape(height, width, 3)

    gids = np.maximum(hits.geom_id[hit_mask], 0) % len(_PALETTE)
    base = _PALETTE[gids]
    if mode == "geom_id":
        img[hit_mask] = base.astype(np.uint8)
        return img.reshape(height, width, 3)

    # Shaded mode: two-sided Lambertian term from face normals + subtle distance attenuation
    normals = scene.mesh.face_normals()
    n = np.nan_to_num(normals[hits.prim_id[hit_mask]], nan=0.0)
    light = np.array([0.45, -0.35, 0.82], dtype=np.float64)
    light /= np.linalg.norm(light)
    ndotl = np.abs(np.einsum("ij,j->i", n, light))
    diag = max(scene.diagonal(), 1e-6)
    fog = np.exp(-0.25 * hits.t[hit_mask] / diag)
    shade = 0.28 + 0.72 * ndotl
    rgb = base * (shade * fog)[:, None] + _SKY.astype(np.float64) * (1.0 - fog)[:, None]
    img[hit_mask] = np.clip(rgb, 0, 255).astype(np.uint8)
    return img.reshape(height, width, 3)


def render_camera_png(
    scene: Scene,
    rays: RayBatch,
    hits: HitBatch,
    width: int,
    height: int,
    path: str | Path,
    *,
    mode: Literal["shaded", "depth", "geom_id"] = "shaded",
    max_distance: float | None = None,
) -> Path:
    """Render a pinhole camera trace directly to a PNG file."""
    rgb = render_camera_image(
        scene, rays, hits, width, height, mode=mode, max_distance=max_distance
    )
    return write_png(path, rgb)
