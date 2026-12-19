"""Cross-backend accuracy comparison against the FP64 reference (GB-1 A1, V-G-04/05)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from rftrace.rays.batch import HitBatch, RayBatch
from rftrace.reference.intersect import EDGE_MARGIN_TOL, GAP_REL_TOL, Robustness
from rftrace.scene.scene import Scene

#: GB-1 A1 relative distance tolerance for FP32 backends (benchmarks/README.md).
GB1_A1_T_REL_TOL = 1e-5


@dataclass(frozen=True)
class AccuracyReport:
    """Structured accuracy comparison between an FP32 backend and the FP64 reference."""

    n_rays: int
    n_ref_hits: int
    n_robust: int
    n_non_robust: int
    diagonal: float
    t_rel_tol: float
    edge_margin_tol: float
    gap_rel_tol: float
    robust_hit_miss_disagreements: int
    robust_prim_id_disagreements: int
    robust_geom_id_disagreements: int
    robust_t_violations: int
    robust_max_dt_over_d: float
    robust_p99_dt_over_d: float
    non_robust_disagreements: int
    non_robust_disagreement_rate: float
    any_hit_robust_disagreements: int
    worst_robust_cos_inc: float | None
    passed_a1: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compare_to_reference(
    scene: Scene,
    rays: RayBatch,
    ref_hits: HitBatch,
    ref_robustness: Robustness,
    backend_hits: HitBatch,
    backend_any_hit: np.ndarray | None = None,
    *,
    t_rel_tol: float = GB1_A1_T_REL_TOL,
    edge_margin_tol: float = EDGE_MARGIN_TOL,
    gap_rel_tol: float = GAP_REL_TOL,
) -> AccuracyReport:
    """Compare backend hits to the FP64 reference under GB-1 A1 criteria."""
    n = len(rays)
    if len(ref_hits) != n or len(backend_hits) != n:
        raise ValueError("rays, ref_hits, and backend_hits must have identical length")
    d_scale = scene.diagonal()
    if d_scale <= 0:
        raise ValueError("scene diagonal must be > 0")

    non_robust = ref_robustness.non_robust(
        ref_hits, d_scale, margin_tol=edge_margin_tol, gap_rel_tol=gap_rel_tol
    )
    robust = ~non_robust

    hit_disagree = ref_hits.hit != backend_hits.hit
    prim_disagree = ref_hits.prim_id != backend_hits.prim_id
    geom_disagree = ref_hits.geom_id != backend_hits.geom_id

    rob_hit_disagree = int(np.sum(hit_disagree & robust))
    rob_prim_disagree = int(np.sum(prim_disagree & robust))
    rob_geom_disagree = int(np.sum(geom_disagree & robust))

    rob_both_hit = robust & ref_hits.hit & backend_hits.hit
    if np.any(rob_both_hit):
        dt_over_d = np.abs(backend_hits.t[rob_both_hit] - ref_hits.t[rob_both_hit]) / d_scale
        max_dt = float(np.max(dt_over_d))
        p99_dt = float(np.percentile(dt_over_d, 99))
        t_viol = int(np.sum(dt_over_d > t_rel_tol))
        worst_idx = int(np.flatnonzero(rob_both_hit)[int(np.argmax(dt_over_d))])
        normals = scene.mesh.face_normals()
        face_n = normals[ref_hits.prim_id[worst_idx]]
        worst_cos = float(abs(np.dot(rays.directions[worst_idx], face_n)))
    else:
        max_dt = 0.0
        p99_dt = 0.0
        t_viol = 0
        worst_cos = None

    n_non_rob = int(np.sum(non_robust))
    if n_non_rob > 0:
        with np.errstate(invalid="ignore"):
            nr_t_bad = (
                ref_hits.hit[non_robust]
                & backend_hits.hit[non_robust]
                & (
                    np.abs(backend_hits.t[non_robust] - ref_hits.t[non_robust])
                    > t_rel_tol * d_scale
                )
            )
        nr_dis = int(np.sum(hit_disagree[non_robust] | prim_disagree[non_robust] | nr_t_bad))
        nr_rate = nr_dis / n_non_rob
    else:
        nr_dis = 0
        nr_rate = 0.0

    any_dis = 0
    if backend_any_hit is not None:
        any_arr = np.asarray(backend_any_hit, dtype=bool)
        if any_arr.shape != (n,):
            raise ValueError("backend_any_hit must have shape (R,)")
        any_dis = int(np.sum((any_arr != ref_hits.hit) & robust))

    passed = (
        rob_hit_disagree == 0
        and rob_prim_disagree == 0
        and rob_geom_disagree == 0
        and t_viol == 0
        and any_dis == 0
    )
    return AccuracyReport(
        n_rays=n,
        n_ref_hits=int(np.sum(ref_hits.hit)),
        n_robust=int(np.sum(robust)),
        n_non_robust=n_non_rob,
        diagonal=d_scale,
        t_rel_tol=t_rel_tol,
        edge_margin_tol=edge_margin_tol,
        gap_rel_tol=gap_rel_tol,
        robust_hit_miss_disagreements=rob_hit_disagree,
        robust_prim_id_disagreements=rob_prim_disagree,
        robust_geom_id_disagreements=rob_geom_disagree,
        robust_t_violations=t_viol,
        robust_max_dt_over_d=max_dt,
        robust_p99_dt_over_d=p99_dt,
        non_robust_disagreements=nr_dis,
        non_robust_disagreement_rate=nr_rate,
        any_hit_robust_disagreements=any_dis,
        worst_robust_cos_inc=worst_cos,
        passed_a1=passed,
    )
