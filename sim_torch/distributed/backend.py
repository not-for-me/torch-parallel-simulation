"""Simulated process group backend for distributed communication."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProcessGroup:
    """Represents a group of GPU processes that communicate together."""

    rank: int
    world_size: int
    backend: str = "nccl"

    def __repr__(self) -> str:
        return f"ProcessGroup(rank={self.rank}, world_size={self.world_size})"


def init_process_group(
    backend: str = "nccl",
    rank: int = 0,
    world_size: int = 1,
) -> ProcessGroup:
    """Initialize a simulated process group (single-process version for Phase 1)."""
    return ProcessGroup(rank=rank, world_size=world_size, backend=backend)
