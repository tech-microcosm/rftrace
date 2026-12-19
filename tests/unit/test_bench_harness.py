"""Unit and integration tests for the GB-1 benchmark harness (src/rftrace/bench/)."""

import json

import pytest

from rftrace.bench import load_gb1_config, run_gb1, summarize_times
from rftrace.bench.config import GB1Config, WorkloadGroup


def test_summarize_times():
    s = summarize_times([1.0, 2.0, 3.0, 4.0, 5.0])
    assert s.samples == 5
    assert s.median_s == pytest.approx(3.0)
    assert s.min_s == pytest.approx(1.0)
    assert s.max_s == pytest.approx(5.0)
    assert s.mean_s == pytest.approx(3.0)
    assert s.iqr_s == pytest.approx(2.0)
    assert s.cv == pytest.approx((2.5**0.5) / 3.0)
    with pytest.raises(ValueError):
        summarize_times([])


def test_load_committed_configs():
    smoke = load_gb1_config("configs/benchmarks/gb1_embree_smoke.toml")
    assert smoke.backend == "embree" and smoke.warmup_runs >= 3 and smoke.measured_runs >= 10
    base = load_gb1_config("configs/benchmarks/gb1_embree_baseline.toml")
    assert base.capture_probes is True and len(base.groups) == 4


def test_invalid_config_rejected(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text(
        """
benchmark = "GB-1"
[[groups]]
name = "g"
scene_types = ["invalid_scene"]
triangle_counts = [100]
ray_types = ["coherent"]
ray_counts = [100]
queries = ["closest"]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown scene_type"):
        load_gb1_config(bad)


def test_run_gb1_provenance_accuracy_and_skip(tmp_path):
    out_file = tmp_path / "gb1_test.json"
    cfg = GB1Config(
        benchmark="GB-1",
        description="unit test",
        backend="embree",
        backend_options={"robust": True, "num_threads": 2},
        scene_seed=1,
        ray_seed=2,
        warmup_runs=1,
        measured_runs=3,
        ray_budget_bytes=16_000,  # force multi-batch execution
        max_host_memory_bytes=2_000_000,  # allows N=100, skips N=100_000 cleanly (A5)
        accuracy_max_triangles=1000,
        accuracy_max_rays=1000,
        capture_probes=False,
        groups=(
            WorkloadGroup(
                name="tiny",
                scene_types=("boxes",),
                triangle_counts=(100, 100_000),
                ray_types=("coherent",),
                ray_counts=(500,),
                queries=("closest", "any"),
                packet_sizes=(1,),
                coherent_hints=(None,),
                check_accuracy=True,
            ),
        ),
    )

    payload = run_gb1(cfg, output_path=out_file, verbose=False)
    assert out_file.is_file()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["summary"] == loaded["summary"]

    # A4 provenance keys
    for key in (
        "schema_version",
        "benchmark",
        "started_at",
        "finished_at",
        "git",
        "config",
        "precision",
        "timing_method",
        "backend_capabilities",
        "environment",
        "gpu_state_start",
        "gpu_state_end",
        "summary",
        "results",
    ):
        assert key in loaded

    s = loaded["summary"]
    assert s["completed"] == 2 and s["skipped"] == 2  # N=100 ok (closest+any), N=100_000 skipped
    assert s["all_deterministic"] is True
    assert s["accuracy_checked"] == 2 and s["accuracy_all_passed"] is True

    ok_recs = [r for r in loaded["results"] if r["status"] == "ok"]
    assert all(r["batches"] > 1 for r in ok_recs)  # ray_budget_bytes enforced
    assert all(len(r["scene_checksum"]) == 64 and len(r["ray_checksum"]) == 64 for r in ok_recs)
    assert loaded["summary"]["host_peak_rss_bytes"] > 0
    assert all(r["memory"]["host_rss_bytes"] > 0 for r in ok_recs)
    skipped = [r for r in loaded["results"] if r["status"] == "skipped"]
    assert all("skip_reason" in r for r in skipped)
