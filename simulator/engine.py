"""Simulation engine: orchestrates training loop across simulated GPUs.

Phase 1: Single-process sequential simulation of N GPUs.
Phase 2 will extend this to multi-process execution.
"""

from __future__ import annotations

from sim_torch.tensor import SimTensor
from sim_torch.nn.module import SimModule
from sim_torch.distributed.backend import ProcessGroup
from sim_torch.distributed.ddp import SimDDP
from sim_torch.distributed.fsdp import SimFSDP
from simulator.config import SimConfig
from simulator.events import EventLog, TrainingEvent


class SimulationEngine:
    """Orchestrates distributed training simulation."""

    def __init__(self, model: SimModule, config: SimConfig) -> None:
        self.model = model
        self.config = config
        self.event_log = EventLog()

    def run(self) -> dict:
        """Run the full simulation and return results summary.

        Simulates N GPUs sequentially in a single process.
        Each GPU runs the same training step with identical timing.
        """
        all_step_results: list[dict] = []

        for epoch in range(self.config.num_epochs):
            for step in range(self.config.num_steps_per_epoch):
                step_results = self._simulate_one_step(epoch, step)
                all_step_results.append(step_results)

        return {
            "config": {
                "strategy": self.config.strategy,
                "num_gpus": self.config.num_gpus,
                "num_epochs": self.config.num_epochs,
                "steps_per_epoch": self.config.num_steps_per_epoch,
            },
            "steps": all_step_results,
            "event_summary": self.event_log.summary(),
        }

    def _simulate_one_step(self, epoch: int, step: int) -> dict:
        """Simulate one training step across all GPUs."""
        # Create a dummy input tensor
        input_tensor = SimTensor(
            shape=(self.config.batch_size_per_gpu, 3, 224, 224),
            device="cuda:0",
        )

        gpu_results: list[dict] = []
        for gpu_id in range(self.config.num_gpus):
            pg = ProcessGroup(rank=gpu_id, world_size=self.config.num_gpus)

            if self.config.strategy == "ddp":
                wrapper = SimDDP(self.model, pg, self.config.bucket_size_mb)
                timing_result = wrapper.simulate_step(input_tensor, self.config.timing)
            elif self.config.strategy == "fsdp":
                wrapper = SimFSDP(self.model, pg, self.config.num_gpus)
                timing_result = wrapper.simulate_step(input_tensor, self.config.timing)
            else:
                raise ValueError(f"Unknown strategy: {self.config.strategy}")

            # Log events for this GPU
            timestamp = 0.0
            for phase, duration in timing_result.items():
                if phase.endswith("_ms") and phase != "step_wall_ms":
                    self.event_log.log(TrainingEvent(
                        timestamp_ms=timestamp,
                        gpu_id=gpu_id,
                        phase=phase.replace("_ms", ""),
                        duration_ms=duration,
                        metadata={"epoch": epoch, "step": step},
                    ))
                    timestamp += duration

            gpu_results.append(timing_result)

        # All GPUs have identical timing in Phase 1 (sequential sim)
        return {
            "epoch": epoch,
            "step": step,
            "gpu_results": gpu_results,
            "step_wall_ms": gpu_results[0].get("step_wall_ms", 0),
        }
