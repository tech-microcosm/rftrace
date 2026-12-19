"""Benchmark harness, accuracy comparison, and provenance utilities."""

from rftrace.bench.accuracy import GB1_A1_T_REL_TOL, AccuracyReport, compare_to_reference
from rftrace.bench.config import GB1Config, WorkloadGroup, load_gb1_config
from rftrace.bench.gb1 import generate_gb1_rays, run_gb1
from rftrace.bench.stats import TimingSummary, summarize_times

__all__ = [
    "GB1_A1_T_REL_TOL",
    "AccuracyReport",
    "GB1Config",
    "TimingSummary",
    "WorkloadGroup",
    "compare_to_reference",
    "generate_gb1_rays",
    "load_gb1_config",
    "run_gb1",
    "summarize_times",
]
