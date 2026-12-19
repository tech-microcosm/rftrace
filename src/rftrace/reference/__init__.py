"""FP64 reference intersection: brute-force ray–triangle and closed-form primitives."""

from rftrace.reference.analytic import ray_aabb, ray_sphere
from rftrace.reference.intersect import Robustness, intersect

__all__ = ["Robustness", "intersect", "ray_aabb", "ray_sphere"]
