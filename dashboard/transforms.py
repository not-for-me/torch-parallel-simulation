"""Transform engine output into chart-ready JSON for the dashboard."""

from __future__ import annotations

from collections import defaultdict
from simulator.events import EventLog
from sim_torch.nn.module import SimModule
from sim_torch.distributed.backend import ProcessGroup
from sim_torch.distributed.ddp import SimDDP
from sim_torch.distributed.fsdp import SimFSDP

MB = 1024 ** 2

# Phases to exclude from visualizations
_SKIP = {"overlap_savings", "step_wall"}


def build_timeline(
    event_log: EventLog,
    strategy: str,
    step_results: list[dict],
) -> list[dict]:
    """Build a Gantt-style timeline grouped by (gpu_id, step).

    For DDP, allreduce overlaps with the tail of backward.
    For FSDP, phases are sequential.
    """
    rows: list[dict] = []

    # Group step_results by (gpu_id, step) with cumulative offsets
    for step_idx, sr in enumerate(step_results):
        # Offset = sum of prior step wall times for this GPU
        step_offset = sum(s["step_wall_ms"] for s in step_results[:step_idx])

        for gpu_id, gpu_timing in enumerate(sr["gpu_results"]):
            segments = _build_segments(strategy, gpu_timing, step_offset)
            rows.append({
                "gpu_id": gpu_id,
                "step": step_idx,
                "segments": segments,
            })

    return rows


def _build_segments(
    strategy: str, timing: dict, offset: float
) -> list[dict]:
    """Compute phase segments for a single (gpu, step)."""
    segments: list[dict] = []

    if strategy == "ddp":
        fwd = timing["forward_ms"]
        bwd = timing["backward_ms"]
        ar = timing["allreduce_ms"]
        overlap = timing["overlap_savings_ms"]

        forward_end = offset + fwd
        backward_end = forward_end + bwd
        ar_start = backward_end - overlap
        ar_end = ar_start + ar
        opt_start = max(backward_end, ar_end)

        segments = [
            {"phase": "forward", "start_ms": offset, "duration_ms": fwd},
            {"phase": "backward", "start_ms": forward_end, "duration_ms": bwd},
            {"phase": "allreduce", "start_ms": ar_start, "duration_ms": ar},
            {"phase": "optimizer", "start_ms": opt_start,
             "duration_ms": timing["optimizer_ms"]},
        ]
    else:
        # FSDP: sequential phases
        cursor = offset
        for key, val in timing.items():
            phase = key.removesuffix("_ms")
            if phase in _SKIP or not key.endswith("_ms"):
                continue
            segments.append({
                "phase": phase, "start_ms": cursor, "duration_ms": val,
            })
            cursor += val

    return segments


def build_step_breakdown(results: dict, strategy: str) -> list[dict]:
    """Flatten each step into {phase_name: ms} for stacked bar charts."""
    breakdown: list[dict] = []

    for step_data in results["steps"]:
        gpu0 = step_data["gpu_results"][0]
        phases: dict[str, float] = {}
        for key, val in gpu0.items():
            phase = key.removesuffix("_ms")
            if phase in _SKIP or not key.endswith("_ms"):
                continue
            phases[phase] = val
        breakdown.append({
            "step": step_data["step"],
            "phases": phases,
            "step_wall_ms": step_data["step_wall_ms"],
        })

    return breakdown


def calc_utilization(results: dict, strategy: str) -> dict:
    """Average compute-utilization and comm-overhead across all steps."""
    total_compute = 0.0
    total_comm = 0.0
    total_wall = 0.0

    for step_data in results["steps"]:
        t = step_data["gpu_results"][0]
        if strategy == "ddp":
            compute = t["forward_ms"] + t["backward_ms"]
            comm = max(0, t["allreduce_ms"] - t["overlap_savings_ms"])
        else:
            compute = t["forward_compute_ms"] + t["backward_compute_ms"]
            comm = (
                t["forward_allgather_ms"]
                + t["backward_allgather_ms"]
                + t["backward_reduce_scatter_ms"]
            )
        total_compute += compute
        total_comm += comm
        total_wall += step_data["step_wall_ms"]

    if total_wall == 0:
        return {"utilization": 0.0, "comm_overhead": 0.0}

    return {
        "utilization": round(total_compute / total_wall, 4),
        "comm_overhead": round(total_comm / total_wall, 4),
    }


def build_memory_comparison(
    model: SimModule,
    num_gpus: int,
    bucket_size_mb: float = 25.0,
) -> dict:
    """Compare per-GPU memory footprint between DDP and FSDP."""
    total_bytes = sum(p.nbytes for p in model.parameters())
    param_mb = total_bytes / MB

    # DDP: full model + full gradients + optimizer (2x for Adam moments)
    ddp_info = {
        "params_mb": round(param_mb, 2),
        "gradients_mb": round(param_mb, 2),
        "optimizer_state_mb": round(param_mb * 2, 2),
        "total_mb": round(param_mb * 4, 2),
    }

    # FSDP: sharded params + largest layer unsharded + optimizer on shard
    pg = ProcessGroup(rank=0, world_size=num_gpus)
    fsdp_wrapper = SimFSDP(model, pg, num_gpus)
    fsdp_mem = fsdp_wrapper.memory_per_gpu()
    fsdp_info = {k: round(v, 2) for k, v in fsdp_mem.items()}

    return {"ddp": ddp_info, "fsdp": fsdp_info}
