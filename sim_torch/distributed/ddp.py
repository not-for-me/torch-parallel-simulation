"""SimDDP: Simulates DistributedDataParallel behavior.

Key behaviors:
1. Each process has a FULL copy of the model
2. Forward pass: independent per GPU
3. Backward pass: gradients computed independently
4. Gradient sync: AllReduce across all GPUs (bucketed + overlapped with backward)
5. All GPUs end up with identical parameters after optimizer step
"""

from __future__ import annotations

from sim_torch.tensor import SimTensor
from sim_torch.nn.module import SimModule
from sim_torch.distributed.backend import ProcessGroup
from simulator.timing import TimingConfig

MB = 1024 ** 2


class SimDDP:
    """Simulates DistributedDataParallel gradient synchronization."""

    def __init__(
        self,
        module: SimModule,
        process_group: ProcessGroup,
        bucket_size_mb: float = 25.0,
    ) -> None:
        self.module = module
        self.process_group = process_group
        self.bucket_size_mb = bucket_size_mb
        self.buckets = self._create_buckets()

    def _create_buckets(self) -> list[list[SimTensor]]:
        """Group parameters into communication buckets (reverse order).

        DDP iterates parameters in reverse (last layer first)
        and groups them into buckets of ~bucket_size_mb.
        """
        buckets: list[list[SimTensor]] = []
        current_bucket: list[SimTensor] = []
        current_size = 0.0

        for param in reversed(list(self.module.parameters())):
            current_bucket.append(param)
            current_size += param.nbytes / MB
            if current_size >= self.bucket_size_mb:
                buckets.append(current_bucket)
                current_bucket = []
                current_size = 0.0

        if current_bucket:
            buckets.append(current_bucket)

        return buckets

    def memory_per_gpu_mb(self) -> float:
        """DDP: each GPU holds full model + gradients + optimizer state."""
        total_param_bytes = sum(p.nbytes for p in self.module.parameters())
        # params + gradients (same size as params)
        return total_param_bytes * 2 / MB

    def simulate_step(self, input_tensor: SimTensor, timing: TimingConfig) -> dict:
        """Simulate one complete DDP training step. Returns timing breakdown."""
        events: dict[str, float] = {}

        # Phase 1: Forward (independent per GPU)
        forward_time = self._sim_forward(input_tensor, timing)
        events["forward_ms"] = forward_time

        # Phase 2+3: Backward + overlapped AllReduce
        backward_time, allreduce_time, overlap_savings = (
            self._sim_backward_with_overlap(timing)
        )
        events["backward_ms"] = backward_time
        events["allreduce_ms"] = allreduce_time
        events["overlap_savings_ms"] = overlap_savings

        # Phase 4: Optimizer step
        optim_time = self._sim_optimizer(timing)
        events["optimizer_ms"] = optim_time

        # Wall clock = forward + backward + non-overlapped allreduce + optimizer
        events["step_wall_ms"] = (
            forward_time
            + backward_time
            + max(0, allreduce_time - overlap_savings)
            + optim_time
        )

        return events

    def _sim_forward(self, input_tensor: SimTensor, timing: TimingConfig) -> float:
        """Estimate forward pass time based on model parameter count."""
        total_params_mb = sum(p.nbytes for p in self.module.parameters()) / MB
        return total_params_mb * timing.forward_ms_per_gflop * 10

    def _sim_backward_with_overlap(
        self, timing: TimingConfig
    ) -> tuple[float, float, float]:
        """Simulate backward pass with overlapped AllReduce.

        In real DDP:
        - Backward computes gradients layer by layer (last -> first)
        - As each bucket fills, AllReduce starts for that bucket
        - Later buckets' AllReduce runs while earlier layers' backward continues

        Timeline:
          Backward:  [Layer N] [Layer N-1] [Layer N-2] ... [Layer 1]
          AllReduce:        [Bucket 0]         [Bucket 1]    [Bucket 2]
                            ^overlapped^       ^overlapped^
        """
        total_params_mb = sum(p.nbytes for p in self.module.parameters()) / MB
        backward_time = total_params_mb * timing.backward_ms_per_gflop * 10

        # AllReduce cost per bucket
        allreduce_per_bucket = (
            timing.allreduce_latency_ms
            + self.bucket_size_mb * timing.allreduce_ms_per_mb
        )
        total_allreduce = allreduce_per_bucket * len(self.buckets)

        # Overlap: all buckets except the last one can overlap with backward
        overlappable = allreduce_per_bucket * max(0, len(self.buckets) - 1)
        overlap_savings = min(overlappable, backward_time * 0.7)

        return backward_time, total_allreduce, overlap_savings

    def _sim_optimizer(self, timing: TimingConfig) -> float:
        """Optimizer step time — proportional to parameter count."""
        total_params_mb = sum(p.nbytes for p in self.module.parameters()) / MB
        return total_params_mb * 0.1
