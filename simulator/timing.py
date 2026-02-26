"""TimingConfig: Configurable latencies for each phase of distributed training."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TimingConfig:
    """Configurable latencies for each phase of training.

    All values are in milliseconds. Adjust these to simulate different
    hardware configurations (fast NVLink vs slow Ethernet, SSD vs HDD, etc.).
    """

    # --- Data Loading ---
    disk_read_ms_per_mb: float = 2.0          # SSD read speed
    cpu_preprocess_ms_per_sample: float = 5.0  # decode + augment
    h2d_transfer_ms_per_mb: float = 0.5        # PCIe bandwidth

    # --- Compute ---
    forward_ms_per_gflop: float = 0.1          # GPU compute speed
    backward_ms_per_gflop: float = 0.15        # ~1.5x forward

    # --- Communication ---
    allreduce_latency_ms: float = 1.0          # fixed overhead per op
    allreduce_ms_per_mb: float = 0.2           # bandwidth-dependent
    allgather_ms_per_mb: float = 0.25          # FSDP: slightly more expensive
    reduce_scatter_ms_per_mb: float = 0.25

    @staticmethod
    def nvlink_profile() -> TimingConfig:
        """High-bandwidth intra-node (NVLink ~600 GB/s)."""
        return TimingConfig(
            allreduce_latency_ms=0.5,
            allreduce_ms_per_mb=0.05,
            allgather_ms_per_mb=0.06,
            reduce_scatter_ms_per_mb=0.06,
        )

    @staticmethod
    def ethernet_profile() -> TimingConfig:
        """Low-bandwidth inter-node (10GbE) — shows communication bottleneck."""
        return TimingConfig(
            allreduce_latency_ms=5.0,
            allreduce_ms_per_mb=2.0,
            allgather_ms_per_mb=2.5,
            reduce_scatter_ms_per_mb=2.5,
        )

    @staticmethod
    def slow_disk_profile() -> TimingConfig:
        """HDD or network storage — shows data loading bottleneck."""
        return TimingConfig(
            disk_read_ms_per_mb=20.0,
            cpu_preprocess_ms_per_sample=15.0,
        )
