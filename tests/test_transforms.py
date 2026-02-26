"""Tests for dashboard data transforms."""

from models.simple_cnn import SimpleCNN
from simulator.config import SimConfig
from simulator.timing import TimingConfig
from simulator.engine import SimulationEngine
from dashboard.transforms import (
    build_timeline,
    build_step_breakdown,
    calc_utilization,
    build_memory_comparison,
)


def _run_engine(strategy: str, num_gpus: int = 2, num_steps: int = 2) -> tuple:
    """Helper: run simulation engine and return (engine, results)."""
    model = SimpleCNN()
    cfg = SimConfig(
        num_gpus=num_gpus,
        strategy=strategy,
        num_epochs=1,
        num_steps_per_epoch=num_steps,
        timing=TimingConfig.nvlink_profile(),
    )
    engine = SimulationEngine(model, cfg)
    results = engine.run()
    return engine, results


# ── build_timeline ──


def test_build_timeline_ddp():
    engine, results = _run_engine("ddp")
    timeline = build_timeline(engine.event_log, "ddp", results["steps"])

    assert len(timeline) > 0
    gpu_ids = {row["gpu_id"] for row in timeline}
    assert 0 in gpu_ids
    assert 1 in gpu_ids

    # Check DDP phases
    first_row = timeline[0]
    phase_names = {seg["phase"] for seg in first_row["segments"]}
    assert "forward" in phase_names
    assert "backward" in phase_names
    assert "allreduce" in phase_names
    assert "optimizer" in phase_names

    # Verify start_ms values are sequential/overlapped (forward starts first)
    segments = first_row["segments"]
    forward_seg = next(s for s in segments if s["phase"] == "forward")
    backward_seg = next(s for s in segments if s["phase"] == "backward")
    assert backward_seg["start_ms"] >= forward_seg["start_ms"] + forward_seg["duration_ms"]


def test_build_timeline_fsdp():
    engine, results = _run_engine("fsdp")
    timeline = build_timeline(engine.event_log, "fsdp", results["steps"])

    assert len(timeline) > 0
    first_row = timeline[0]
    phase_names = {seg["phase"] for seg in first_row["segments"]}
    assert "forward_compute" in phase_names
    assert "forward_allgather" in phase_names
    assert "backward_compute" in phase_names
    assert "backward_allgather" in phase_names
    assert "backward_reduce_scatter" in phase_names
    assert "optimizer" in phase_names


# ── build_step_breakdown ──


def test_build_step_breakdown_ddp():
    _, results = _run_engine("ddp")
    breakdown = build_step_breakdown(results, "ddp")

    assert len(breakdown) > 0
    phases = breakdown[0]["phases"]

    # Keys should have no "_ms" suffix
    for key in phases:
        assert not key.endswith("_ms"), f"Key '{key}' should not end with '_ms'"

    # "step_wall" and "overlap_savings" should be excluded from phases
    assert "step_wall" not in phases
    assert "overlap_savings" not in phases


def test_build_step_breakdown_fsdp():
    _, results = _run_engine("fsdp")
    breakdown = build_step_breakdown(results, "fsdp")

    assert len(breakdown) > 0
    phases = breakdown[0]["phases"]

    assert "forward_compute" in phases
    assert "forward_allgather" in phases
    assert "backward_compute" in phases
    assert "backward_allgather" in phases
    assert "backward_reduce_scatter" in phases
    assert "optimizer" in phases


# ── calc_utilization ──


def test_calc_utilization_ddp():
    _, results = _run_engine("ddp")
    util = calc_utilization(results, "ddp")

    assert 0 < util["utilization"] <= 1
    assert 0 <= util["comm_overhead"] <= 1
    assert util["utilization"] + util["comm_overhead"] <= 1.0001  # float tolerance


def test_calc_utilization_fsdp():
    _, results = _run_engine("fsdp")
    util = calc_utilization(results, "fsdp")

    assert 0 < util["utilization"] <= 1
    assert 0 <= util["comm_overhead"] <= 1
    assert util["utilization"] + util["comm_overhead"] <= 1.0001


# ── build_memory_comparison ──


def test_build_memory_comparison():
    model = SimpleCNN()
    mem = build_memory_comparison(model, num_gpus=4)

    # DDP keys
    ddp = mem["ddp"]
    assert "params_mb" in ddp
    assert "gradients_mb" in ddp
    assert "optimizer_state_mb" in ddp
    assert "total_mb" in ddp
    assert ddp["total_mb"] > 0

    # FSDP keys
    fsdp = mem["fsdp"]
    assert "sharded_params_mb" in fsdp
    assert "unsharded_layer_mb" in fsdp
    assert "optimizer_state_mb" in fsdp
    assert "total_mb" in fsdp
    assert fsdp["total_mb"] > 0

    # FSDP should use less total memory per GPU than DDP
    assert fsdp["total_mb"] < ddp["total_mb"]
