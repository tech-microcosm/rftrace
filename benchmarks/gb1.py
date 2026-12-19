#!/usr/bin/env python3
"""Run a GB-1 geometry benchmark from a TOML configuration file.

Usage:
    .venv/Scripts/python.exe benchmarks/gb1.py configs/benchmarks/gb1_embree_smoke.toml
    .venv/Scripts/python.exe benchmarks/gb1.py configs/benchmarks/gb1_embree_baseline.toml \
        --out results/gb1_embree_baseline.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from rftrace.bench import load_gb1_config, run_gb1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="Path to GB-1 TOML configuration")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: results/<stem>_<timestamp>.json)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args()

    cfg = load_gb1_config(args.config)
    out = args.out
    if out is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path("results") / f"{args.config.stem}_{stamp}.json"

    payload = run_gb1(cfg, output_path=out, verbose=not args.quiet)
    summary = payload["summary"]
    print(
        f"Summary: completed={summary['completed']}/{summary['total_workloads']} "
        f"skipped={summary['skipped']} deterministic={summary['all_deterministic']} "
        f"accuracy_ok={summary['accuracy_all_passed']} ({summary['accuracy_checked']} checked) "
        f"cv_warnings={summary['cv_warnings']}"
    )
    return 0 if (summary["all_deterministic"] and summary["accuracy_all_passed"]) else 1


if __name__ == "__main__":
    sys.exit(main())
