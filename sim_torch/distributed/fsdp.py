"""SimFSDP: Simulates FullyShardedDataParallel behavior.

Key behaviors:
1. Each GPU holds only 1/N of model parameters (sharded)
2. Forward pass per layer:
   a. AllGather: collect full parameters for this layer from all GPUs
   b. Compute forward for this layer
   c. Discard non-local shards (free memory)
3. Backward pass per layer (reverse):
   a. AllGather: collect full parameters again
   b. Compute gradients
   c. ReduceScatter: each GPU gets gradient shard for its params
   d. Discard non-local shards
4. Optimizer updates only local shard

Memory profile: O(Model/N + LargestLayer + Activations)
vs DDP:         O(Model + Activations)
"""

from __future__ import annotations

from sim_torch.tensor import SimTensor
from sim_torch.nn.module import SimModule
from sim_torch.distributed.backend import ProcessGroup
from simulator.timing import TimingConfig

MB = 1024 ** 2


class SimFSDP:
    """Simulates FullyShardedDataParallel memory sharding and communication."""

    def __init__(
        self,
        module: SimModule,
        process_group: ProcessGroup,
        world_size: int,
    ) -> None:
        self.module = module
        self.process_group = process_group
        self.world_size = world_size
        self.layers = self._get_layers()

    def _get_layers(self) -> list[SimModule]:
        """Get immediate child modules as FSDP sharding units."""
        children = list(self.module.children())
        return children if children else [self.module]

    def memory_per_gpu(self) -> dict[str, float]:
        """Calculate per-GPU memory breakdown for FSDP."""
        total_params_bytes = sum(p.nbytes for p in self.module.parameters())
        largest_layer_bytes = max(
            (sum(p.nbytes for p in layer.parameters()) for layer in self.layers),
            default=0,
        )

        sharded = total_params_bytes / self.world_size / MB
        return {
            "sharded_params_mb": sharded,
            "unsharded_layer_mb": largest_layer_bytes / MB,
            "optimizer_state_mb": sharded * 2,  # Adam: 2x for first/second moment
            "total_mb": (
                total_params_bytes / self.world_size
                + largest_layer_bytes
                + total_params_bytes / self.world_size * 2
            ) / MB,
        }

    def simulate_step(self, input_tensor: SimTensor, timing: TimingConfig) -> dict:
        """Simulate one complete FSDP training step. Returns timing breakdown."""
        events: dict[str, float] = {}

        # Forward: AllGather + compute per layer
        fwd_compute = 0.0
        fwd_comm = 0.0
        for layer in self.layers:
            layer_bytes_mb = sum(p.nbytes for p in layer.parameters()) / MB
            fwd_comm += (
                timing.allgather_ms_per_mb
                * layer_bytes_mb
                * (self.world_size - 1)
                / self.world_size
            )
            fwd_compute += layer_bytes_mb * timing.forward_ms_per_gflop * 10

        events["forward_compute_ms"] = fwd_compute
        events["forward_allgather_ms"] = fwd_comm

        # Backward: AllGather + compute + ReduceScatter per layer (reverse order)
        bwd_compute = 0.0
        bwd_allgather = 0.0
        bwd_reduce_scatter = 0.0
        for layer in reversed(self.layers):
            layer_bytes_mb = sum(p.nbytes for p in layer.parameters()) / MB
            bwd_allgather += (
                timing.allgather_ms_per_mb
                * layer_bytes_mb
                * (self.world_size - 1)
                / self.world_size
            )
            bwd_compute += layer_bytes_mb * timing.backward_ms_per_gflop * 10
            bwd_reduce_scatter += (
                timing.reduce_scatter_ms_per_mb
                * layer_bytes_mb
                * (self.world_size - 1)
                / self.world_size
            )

        events["backward_compute_ms"] = bwd_compute
        events["backward_allgather_ms"] = bwd_allgather
        events["backward_reduce_scatter_ms"] = bwd_reduce_scatter

        # Optimizer: only update local shard
        total_params_mb = sum(p.nbytes for p in self.module.parameters()) / MB
        events["optimizer_ms"] = total_params_mb / self.world_size * 0.1

        # Wall clock (simplified — some overlap possible)
        events["step_wall_ms"] = (
            fwd_compute + fwd_comm
            + bwd_compute + bwd_allgather + bwd_reduce_scatter
            + events["optimizer_ms"]
        )

        return events
