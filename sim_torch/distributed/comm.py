"""Simulated collective communication operations (AllReduce, AllGather, ReduceScatter)."""

from __future__ import annotations

from simulator.timing import TimingConfig


def calc_allreduce_time_ms(data_size_mb: float, timing: TimingConfig) -> float:
    """Calculate simulated AllReduce time based on data size and timing config."""
    return timing.allreduce_latency_ms + data_size_mb * timing.allreduce_ms_per_mb


def calc_allgather_time_ms(
    data_size_mb: float,
    world_size: int,
    timing: TimingConfig,
) -> float:
    """Calculate simulated AllGather time. Each GPU sends its shard to all others."""
    return timing.allgather_ms_per_mb * data_size_mb * (world_size - 1) / world_size


def calc_reduce_scatter_time_ms(
    data_size_mb: float,
    world_size: int,
    timing: TimingConfig,
) -> float:
    """Calculate simulated ReduceScatter time. Reduce then scatter shards."""
    return timing.reduce_scatter_ms_per_mb * data_size_mb * (world_size - 1) / world_size
