"""Simulation configuration."""

from __future__ import annotations

from dataclasses import dataclass

from simulator.timing import TimingConfig


@dataclass
class SimConfig:
    """Top-level configuration for a simulation run."""

    # Hardware
    num_gpus: int = 4
    gpu_memory_gb: float = 16.0

    # Training
    strategy: str = "ddp"             # "ddp" or "fsdp"
    batch_size_per_gpu: int = 4
    num_epochs: int = 3
    num_steps_per_epoch: int = 100

    # DDP-specific
    bucket_size_mb: float = 25.0

    # Timing
    timing: TimingConfig = None  # type: ignore[assignment]

    # Dashboard
    enable_dashboard: bool = False
    dashboard_port: int = 8000

    def __post_init__(self) -> None:
        if self.timing is None:
            self.timing = TimingConfig()
