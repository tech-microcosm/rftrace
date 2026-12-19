"""Ray generators for GB-1 (docs/geometry.md §3.2). All directions are normalized in FP64."""

from __future__ import annotations

import math

import numpy as np

from rftrace.rays.batch import RayBatch
from rftrace.util.rng import make_rng

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


def _unit(d: np.ndarray) -> np.ndarray:
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def coherent(
    eye,
    look_at,
    width: int,
    height: int,
    *,
    up=(0.0, 0.0, 1.0),
    fov_y_deg: float = 60.0,
    tmin: float = 0.0,
    tmax: float = np.inf,
) -> RayBatch:
    """Pinhole camera grid: ``width × height`` rays through pixel centres, row-major from the top.

    Ray ``k = row · width + col`` passes through image-plane point
    ``x = (2(col + ½)/width − 1)·tan(fov/2)·aspect``, ``y = (1 − 2(row + ½)/height)·tan(fov/2)``
    at unit distance along the view direction.
    """
    if width < 1 or height < 1:
        raise ValueError("width and height must be >= 1")
    eye = np.asarray(eye, dtype=np.float64)
    forward = _unit(np.asarray(look_at, dtype=np.float64) - eye)
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    if np.linalg.norm(right) < 1e-12:
        raise ValueError("up vector is parallel to the view direction")
    right = _unit(right)
    true_up = np.cross(right, forward)
    th = math.tan(math.radians(fov_y_deg) / 2)
    aspect = width / height
    xs = (2 * (np.arange(width) + 0.5) / width - 1) * th * aspect
    ys = (1 - 2 * (np.arange(height) + 0.5) / height) * th
    gx, gy = np.meshgrid(xs, ys)  # (height, width), row-major
    d = forward + gx.reshape(-1, 1) * right + gy.reshape(-1, 1) * true_up
    return RayBatch(np.broadcast_to(eye, d.shape), _unit(d), tmin, tmax)


def fibonacci_directions(n: int) -> np.ndarray:
    """``n`` quasi-uniform unit vectors: ``z_i = 1 − (2i+1)/n``, ``φ_i = i · golden angle``."""
    if n < 1:
        raise ValueError("n must be >= 1")
    i = np.arange(n, dtype=np.float64)
    z = 1.0 - (2.0 * i + 1.0) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = i * GOLDEN_ANGLE
    return _unit(np.column_stack([r * np.cos(phi), r * np.sin(phi), z]))


def point_source(origin, n: int, *, tmin: float = 0.0, tmax: float = np.inf) -> RayBatch:
    """``n`` rays from one point (Tx-like) along Fibonacci-sphere directions (deterministic)."""
    d = fibonacci_directions(n)
    return RayBatch(np.broadcast_to(np.asarray(origin, dtype=np.float64), d.shape), d, tmin, tmax)


def uniform_directions(rng: np.random.Generator, n: int) -> np.ndarray:
    """``n`` directions uniform on the unit sphere (``z ~ U[−1, 1]``, ``φ ~ U[0, 2π)``)."""
    z = rng.uniform(-1.0, 1.0, n)
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return _unit(np.column_stack([r * np.cos(phi), r * np.sin(phi), z]))


def incoherent(aabb, n: int, seed: int, *, tmin: float = 0.0, tmax: float = np.inf) -> RayBatch:
    """``n`` rays with origins uniform in ``aabb`` (``(2, 3)`` [min, max]) and uniform directions.

    Origins are drawn first (``(n, 3)`` uniforms), then directions, from
    ``Generator(PCG64(seed))``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    lo, hi = np.asarray(aabb, dtype=np.float64)
    rng = make_rng(seed)
    origins = lo + rng.random((n, 3)) * (hi - lo)
    return RayBatch(origins, uniform_directions(rng, n), tmin, tmax)
